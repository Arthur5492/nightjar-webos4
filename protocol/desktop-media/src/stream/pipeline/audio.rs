//! Stream audio decoding and SDL/WASAPI playback output, with packet-loss concealment
//! driven from the audio device callback.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use nightjar_core::session::{self, AudioRenderer, AudioSetup};
use sdl3_sys::everything::*;
use crate::media;
use super::super::playout::{Fed, Playout};
use super::{lock, Notice, Shared};

/// Windows 7.1.4 WASAPI exclusive/shared mixer runs at 48 kHz.
#[cfg(any(windows, test))]
const WASAPI_RATE: u32 = 48_000;

/// What decodes each packet into interleaved `f32` frames at the sink sample rate.
pub(in crate::stream) enum AudioDecoder {
    Opus(media::OpusDecoder),
    /// s16le samples, `channels` interleaved.
    Pcm { channels: usize },
    /// s24le samples (packed 3 bytes/sample), `channels` interleaved.
    Pcm24 { channels: usize },
    /// Decoded PCM linearly resampled to `dst_rate` for fixed-rate sinks such as Windows 7.1.4 WASAPI.
    #[cfg(any(windows, test))]
    Resample {
        inner: Box<AudioDecoder>,
        src_rate: u32,
        dst_rate: u32,
        phase: f64,
        prev_frame: Vec<f32>,
        has_prev: bool,
        scratch: Vec<f32>,
    },
}

impl AudioDecoder {
    pub(in crate::stream) fn channels(&self) -> usize {
        match self {
            Self::Opus(decoder) => decoder.channels,
            Self::Pcm { channels } | Self::Pcm24 { channels } => *channels,
            #[cfg(any(windows, test))]
            Self::Resample { inner, .. } => inner.channels(),
        }
    }

    #[cfg(any(windows, test))]
    fn with_target_rate(self, src_rate: u32, dst_rate: u32) -> Self {
        if src_rate == dst_rate || src_rate == 0 || dst_rate == 0 {
            return self;
        }
        let channels = self.channels().max(1);
        Self::Resample {
            inner: Box::new(self),
            src_rate,
            dst_rate,
            phase: 0.0,
            prev_frame: vec![0.0; channels],
            has_prev: false,
            scratch: Vec::new(),
        }
    }

    /// Decodes `packet` into `pcm`, or conceals a lost one for all of `pcm`: Opus with its
    /// concealment, PCM with silence. Returns the samples per channel written.
    pub(in crate::stream) fn decode(&mut self, packet: Option<&[u8]>, pcm: &mut [f32]) -> i32 {
        match self {
            Self::Opus(decoder) => decoder.decode(packet, pcm),
            Self::Pcm24 { channels } => {
                let ch = (*channels).max(1);
                let max_frames = pcm.len() / ch;
                let Some(bytes) = packet else {
                    pcm[..max_frames * ch].fill(0.0);
                    return max_frames as i32;
                };
                let frame_bytes = ch * 3;
                let frames = (bytes.len() / frame_bytes).min(max_frames);
                for (i, chunk) in bytes[..frames * frame_bytes].as_chunks::<3>().0.iter().enumerate() {
                    let raw = (i32::from(chunk[0])
                        | (i32::from(chunk[1]) << 8)
                        | (i32::from(chunk[2]) << 16))
                        << 8
                        >> 8;
                    pcm[i] = (raw as f32) / 8_388_608.0;
                }
                frames as i32
            }
            Self::Pcm { channels } => {
                media::pcm_s16le(packet, *channels, pcm.len() / (*channels).max(1), pcm) as i32
            }
            #[cfg(any(windows, test))]
            Self::Resample {
                inner,
                src_rate,
                dst_rate,
                phase,
                prev_frame,
                has_prev,
                scratch,
            } => {
                let ch = inner.channels().max(1);
                let max_out_frames = pcm.len() / ch;
                let Some(bytes) = packet else {
                    pcm[..max_out_frames * ch].fill(0.0);
                    *has_prev = false;
                    *phase = 0.0;
                    return max_out_frames as i32;
                };
                let min_pcm_frames = bytes.len() / (ch * 2).max(1) + 1;
                let needed_in = ((max_out_frames as u64 * u64::from(*src_rate))
                    .div_ceil(u64::from(*dst_rate)) as usize
                    + 8)
                .max(min_pcm_frames)
                .max(5760);
                scratch.resize(needed_in * ch, 0.0);
                let in_frames = inner.decode(Some(bytes), scratch);
                if in_frames <= 0 {
                    return in_frames;
                }
                let in_frames = in_frames as usize;
                let step = f64::from(*src_rate) / f64::from(*dst_rate);
                let limit = (in_frames - 1) as f64;
                let mut out_frame = 0usize;
                while *phase < limit && out_frame < max_out_frames {
                    let dst = &mut pcm[out_frame * ch..(out_frame + 1) * ch];
                    if *phase < 0.0 {
                        let frac = (*phase + 1.0) as f32;
                        let first = &scratch[..ch];
                        if *has_prev {
                            for c in 0..ch {
                                dst[c] = prev_frame[c] + (first[c] - prev_frame[c]) * frac;
                            }
                        } else {
                            dst.copy_from_slice(first);
                        }
                    } else {
                        let i0 = *phase as usize;
                        let frac = (*phase - i0 as f64) as f32;
                        let a = &scratch[i0 * ch..(i0 + 1) * ch];
                        let b = &scratch[(i0 + 1) * ch..(i0 + 2) * ch];
                        for c in 0..ch {
                            dst[c] = a[c] + (b[c] - a[c]) * frac;
                        }
                    }
                    out_frame += 1;
                    *phase += step;
                }
                prev_frame.copy_from_slice(&scratch[(in_frames - 1) * ch..in_frames * ch]);
                *has_prev = true;
                // Clamp on early output truncation so the next packet never extrapolates with frac < 0.
                *phase = (*phase - in_frames as f64).max(-1.0);
                if out_frame == 0 && max_out_frames > 0 {
                    pcm[..ch].copy_from_slice(&prev_frame[..ch]);
                    out_frame = 1;
                }
                out_frame as i32
            }
        }
    }
}

#[cfg(any(windows, test))]
fn scaled_frame_samples(src_rate: u32, dst_rate: u32, frame_samples: usize) -> usize {
    if src_rate == dst_rate || src_rate == 0 || dst_rate == 0 {
        frame_samples
    } else {
        ((frame_samples as u64 * u64::from(dst_rate)).div_ceil(u64::from(src_rate)) as usize).max(1)
    }
}

/// The passthrough codecs SDL plays here: PCM, which it mixes like decoded Opus to any output.
/// AC3 and E-AC3 need a bitstream output, which SDL has not, so they are never asked for.
/// Mute audio asks for none: Opus is the least to receive for sound nobody hears.
pub fn passthrough_codecs(enabled: bool, mute: bool) -> u8 {
    if enabled && !mute { rubylight_protocol::audio_ext::CODEC_PCM } else { 0 }
}

/// SDL's playback devices and their names.
pub fn playback_devices() -> Vec<(SDL_AudioDeviceID, String)> {
    let mut count = 0;
    // SAFETY: SDL returns an array of `count` ids or null; it is freed below.
    unsafe {
        let ids = SDL_GetAudioPlaybackDevices(&mut count);
        if ids.is_null() {
            return Vec::new();
        }
        let devices = std::slice::from_raw_parts(ids, count.max(0) as usize)
            .iter()
            .map(|&id| {
                let name = SDL_GetAudioDeviceName(id);
                (
                    id,
                    if name.is_null() {
                        String::new()
                    } else {
                        std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned()
                    },
                )
            })
            .collect();
        SDL_free(ids.cast());
        devices
    }
}

/// Unique non-empty playback device names in SDL's order for the settings picker.
pub fn playback_device_names() -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    playback_devices()
        .into_iter()
        .map(|(_, name)| name)
        .filter(|name| !name.is_empty() && seen.insert(name.clone()))
        .collect()
}

/// Matches a saved playback device name against `devices`, falling back to the OS default.
pub fn resolve_playback_device(
    wanted: &str,
    devices: &[(SDL_AudioDeviceID, String)],
) -> SDL_AudioDeviceID {
    let wanted = wanted.trim();
    if wanted.is_empty() {
        return SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
    }
    if let Some((id, _)) = devices.iter().find(|(_, name)| name == wanted) {
        return *id;
    }
    eprintln!("nightjar: audio output {wanted:?} not found; falling back to system default");
    SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK
}

/// The stream's audio renderer: [`Audio`] on this device's output, or with Mute audio one that
/// opens none and plays nothing (`session::SilentAudio`). The audio is received either way.
pub fn audio_renderer(
    shared: Arc<Shared>,
    passthrough: u8,
    mute: bool,
    output_device: String,
) -> Box<dyn AudioRenderer> {
    if mute {
        Box::new(session::SilentAudio)
    } else {
        Box::new(Audio::new(shared, passthrough, output_device))
    }
}

/// How many stream-rate frames the SDL stream's bound output device pulls at once (0 when unknown).
///
/// Never call it holding the stream's lock (`StreamLock`): `SDL_GetAudioDeviceFormat` takes the
/// device's lock, and SDL takes the device's lock before the stream's when it moves a stream to a
/// new default output (`SDL_DefaultAudioDeviceChanged`, on the OS's audio notification thread,
/// CoreAudio's on macOS). Holding both once deadlocked the two on an output change mid-stream, and
/// every later SDL audio call with them: the sound stopped, and leaving the stream froze the
/// launcher on its first UI sound.
///
/// # Safety
/// `stream` must be a live, non-null `SDL_AudioStream`.
unsafe fn sdl_device_frames(stream: *mut SDL_AudioStream, sample_rate: u32) -> usize {
    // SAFETY: caller guarantees `stream` is live; `device` and `device_frames` are valid out-pointers.
    unsafe {
        let mut device = std::mem::zeroed::<SDL_AudioSpec>();
        let mut device_frames = 0;
        if !SDL_GetAudioDeviceFormat(
            SDL_GetAudioStreamDevice(stream),
            &mut device,
            &mut device_frames,
        ) {
            return 0;
        }
        device_frames.max(0) as usize * (sample_rate as usize).max(1) / device.freq.max(1) as usize
    }
}

/// Opus or PCM to an SDL audio stream, with the queue kept short. What runs dry between packets
/// is concealed from SDL's request callback (see [`Playout`]).
pub struct Audio {
    pub shared: Arc<Shared>,
    playout: Option<Arc<Mutex<Playout>>>,
    /// The passthrough codecs the stream asked for (`passthrough_codecs`).
    passthrough: u8,
    /// Preferred SDL playback device name; empty opens the OS default.
    output_device: String,
    stream: *mut SDL_AudioStream,
    /// SDL device ID that `stream` was opened against (default or explicit device ID).
    opened_device_id: SDL_AudioDeviceID,
    /// Stream channel count once initialized, for reopening SDL output on hotplug.
    channels: usize,
    /// Stream sample rate in Hz once initialized, for reopening SDL output on hotplug.
    sample_rate: u32,
    /// Last observed `shared.audio_devices_changed` generation.
    last_device_gen: u64,
    /// 7.1.4's output instead of `stream`: SDL opens at most 8 channels.
    #[cfg(windows)]
    wasapi: Option<super::super::wasapi::Output>,
    /// The callback's reference to `playout`, released after the stream is destroyed.
    callback: *const Mutex<Playout>,
    /// The no-output-device toast was shown: once per stream, not per reopen attempt.
    no_output_noted: bool,
    /// Scratch list of upgraded controller headphone sinks, reused across `play` calls so we
    /// snapshot `shared.controller_audio` before taking the `sink` or `playout` locks.
    controller_sinks: Vec<Arc<Mutex<crate::controller_audio::Playback>>>,
}

// SAFETY: SDL audio streams are thread-safe; the pointers are used by the audio thread and
// SDL's callback only, under the stream's lock.
unsafe impl Send for Audio {}

impl Audio {
    pub fn new(shared: Arc<Shared>, passthrough: u8, output_device: String) -> Self {
        let last_device_gen = shared.audio_devices_changed.load(Ordering::Acquire);
        Self {
            shared,
            playout: None,
            passthrough,
            output_device,
            stream: std::ptr::null_mut(),
            opened_device_id: SDL_AudioDeviceID(0),
            channels: 0,
            sample_rate: 48_000,
            last_device_gen,
            #[cfg(windows)]
            wasapi: None,
            callback: std::ptr::null(),
            no_output_noted: false,
            controller_sinks: Vec::new(),
        }
    }

    /// A failed output open: logged as before, and said once per stream as a toast (the
    /// `EchoCancelOff` notice channel is the generic toast-only notice). Silent continuation
    /// left users with a silent stream and no reason.
    fn note_no_output(&mut self) {
        eprintln!("nightjar: no audio output ({})", crate::sdl::error());
        if !self.no_output_noted {
            self.no_output_noted = true;
            self.shared.notify(Notice::EchoCancelOff(
                crate::strings::tr("No audio output device: this stream plays without sound. Connect an output device or choose one in Settings › Audio.").to_owned(),
            ));
        }
    }

    /// Opens (or reopens after audio device hotplug) SDL's playback stream for `self.playout`.
    fn open_sdl_stream(&mut self, device_id: SDL_AudioDeviceID) {
        let Some(playout) = self.playout.as_ref().cloned() else {
            return;
        };
        if !self.stream.is_null() {
            // SAFETY: opened previously on this Audio instance; destroys callback registration first.
            unsafe { SDL_DestroyAudioStream(self.stream) };
            self.stream = std::ptr::null_mut();
        }
        if !self.callback.is_null() {
            // SAFETY: leaked via Arc::into_raw when the previous stream was opened.
            drop(unsafe { Arc::from_raw(self.callback) });
            self.callback = std::ptr::null();
        }
        self.opened_device_id = SDL_AudioDeviceID(0);
        let spec = SDL_AudioSpec {
            format: SDL_AUDIO_F32,
            channels: self.channels as i32,
            freq: self.sample_rate as i32,
        };
        // SAFETY: SDL audio subsystem is active; `spec` outlives the call.
        unsafe {
            self.stream = SDL_OpenAudioDeviceStream(
                device_id,
                &spec,
                None,
                std::ptr::null_mut(),
            );
            if self.stream.is_null() {
                self.note_no_output();
                self.shared.counters.audio_channels.store(0, Ordering::Relaxed);
                return;
            }
            self.opened_device_id = device_id;
            let device_frames = sdl_device_frames(self.stream, self.sample_rate);
            {
                let mut guard = lock(&playout);
                guard.set_device_frames(device_frames);
                guard.stop();
            }
            self.callback = Arc::into_raw(playout);
            if !SDL_SetAudioStreamGetCallback(self.stream, Some(conceal), self.callback as *mut c_void) {
                eprintln!("nightjar: late audio plays silence, not concealment ({})", crate::sdl::error());
                lock(&*self.callback).without_requests();
            }
            SDL_ResumeAudioStreamDevice(self.stream);
        }
        self.shared
            .counters
            .audio_channels
            .store(self.channels as u64, Ordering::Relaxed);
    }

    /// Re-evaluates SDL playback device routing when an audio device was added or removed.
    fn maybe_reopen_on_hotplug(&mut self) {
        #[cfg(windows)]
        if self.wasapi.is_some() {
            // The WASAPI thread reopens on its own: a default-endpoint change, and (for a named
            // output) a device removal or state change, each re-resolved by name there.
            return;
        }
        let current_gen = self.shared.audio_devices_changed.load(Ordering::Acquire);
        if current_gen == self.last_device_gen {
            return;
        }
        self.last_device_gen = current_gen;
        if self.channels == 0 || self.playout.is_none() {
            return;
        }
        let named = !self.output_device.trim().is_empty();
        // SAFETY: `self.stream` is checked non-null before querying its bound device.
        let detached = !self.stream.is_null()
            && unsafe { SDL_GetAudioStreamDevice(self.stream).0 == 0 };
        // On iOS, CoreAudio route changes and AVAudioSession interruption/background recovery
        // leave the default-playback SDL audio stream stopped or stale without detaching it,
        // so reopen/resume the stream whenever `audio_devices_changed` bumps.
        if !cfg!(any(target_os = "ios", target_os = "tvos"))
            && !self.stream.is_null()
            && !named
            && !detached
        {
            // SDL3 migrates `SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK` transparently on OS default
            // output or format changes (e.g. macOS speakers <-> Bluetooth), which can change
            // the device period without detaching the stream.
            self.refresh_device_frames();
            return;
        }
        let wanted = if named {
            resolve_playback_device(&self.output_device, &playback_devices())
        } else {
            SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK
        };
        if !cfg!(any(target_os = "ios", target_os = "tvos"))
            && !self.stream.is_null()
            && !detached
            && wanted == self.opened_device_id
        {
            self.refresh_device_frames();
            return;
        }
        eprintln!("nightjar: audio output devices changed; reopening playback stream");
        self.open_sdl_stream(wanted);
    }

    /// Hands the playout the period of the device SDL now has the stream on, which a move to a
    /// new default output or a format change can alter.
    ///
    /// The playout's lock alone, never the stream's around it: `sdl_device_frames` takes the
    /// device's lock (see there). `conceal` takes the playout's lock inside the stream's, so
    /// taking it alone keeps that order.
    fn refresh_device_frames(&self) {
        let Some(playout) = self.playout.as_ref() else {
            return;
        };
        if self.stream.is_null() {
            return;
        }
        // SAFETY: `self.stream` is non-null and open until cleanup, which runs on this thread.
        let device_frames = unsafe { sdl_device_frames(self.stream, self.sample_rate) };
        lock(playout).set_device_frames(device_frames);
    }

    /// Where `play` puts what it decoded, locked for the call: the output's lock first, as the
    /// output holds it while it asks the playout for concealment.
    fn sink(&self) -> Sink<'_> {
        #[cfg(windows)]
        if let Some(output) = &self.wasapi {
            return Sink::Wasapi(lock(&output.queue));
        }
        if self.stream.is_null() {
            Sink::None
        } else {
            Sink::Sdl { stream: self.stream, _locked: StreamLock::new(self.stream) }
        }
    }

    /// 7.1.4 through WASAPI (`wasapi`); without an output the stream goes on without sound, as
    /// it does on SDL.
    #[cfg(windows)]
    fn init_wasapi(&mut self, decoder: AudioDecoder, frame_samples: usize) {
        let decoder = decoder.with_target_rate(self.sample_rate, WASAPI_RATE);
        let playout_frame_samples =
            scaled_frame_samples(self.sample_rate, WASAPI_RATE, frame_samples);
        // The picked output device too: WASAPI resolves its name, falling back to the default
        // output (said in the log) when no active endpoint has that name.
        match super::super::wasapi::Output::open_named(&self.output_device) {
            Ok(output) => {
                let period = output.period_frames();
                let playout = Arc::new(Mutex::new(Playout::with_sample_rate(
                    decoder,
                    WASAPI_RATE,
                    playout_frame_samples,
                    period,
                )));
                lock(&output.queue).playout = Some(playout.clone());
                eprintln!(
                    "nightjar: audio: 7.1.4 through WASAPI ({} Hz -> {} Hz), {} frames a period",
                    self.sample_rate, WASAPI_RATE, period
                );
                self.playout = Some(playout);
                self.wasapi = Some(output);
            }
            Err(e) => {
                eprintln!("nightjar: no 7.1.4 audio output ({e})");
                self.playout = Some(Arc::new(Mutex::new(Playout::with_sample_rate(
                    decoder,
                    WASAPI_RATE,
                    playout_frame_samples,
                    0,
                ))));
            }
        }
    }

    fn sink_sample_rate(&self) -> u32 {
        #[cfg(windows)]
        if self.wasapi.is_some() {
            return WASAPI_RATE;
        }
        self.sample_rate
    }

    fn haptics_sample_rate(&self) -> u32 {
        #[cfg(windows)]
        if self.wasapi.is_some() {
            return WASAPI_RATE;
        }
        self.shared
            .counters
            .audio_sample_rate
            .load(Ordering::Relaxed)
            .max(48_000)
    }

    fn play_locked(&self, packet: Option<&[u8]>, playout: &Arc<Mutex<Playout>>) {
        enum LogNote {
            Burst {
                queued_ms: f64,
                target_lead_ms: f64,
                concealed: u64,
                underruns: u64,
            },
            Trimmed {
                queued_ms: f64,
            },
        }
        let mut log_note: Option<LogNote> = None;
        let mut haptics_mono = [0i16; 1920];
        let mut haptics_frames = 0usize;
        {
            // The output's lock first, as SDL takes it before calling `conceal`.
            let mut sink = self.sink();
            let mut playout = lock(playout);
            playout.set_muted(self.shared.background_muted.load(Ordering::Relaxed));
            let channels = playout.channels();
            let bytes_per_sample = 4 * channels as i32;
            let queued = sink.queued();
            let fed = playout.packet(packet, (queued / bytes_per_sample) as usize);
            let counters = &self.shared.counters;
            let rate = self.sink_sample_rate().max(1);
            let bytes_per_us = f64::from(rate) * f64::from(bytes_per_sample) / 1_000_000.0;
            counters
                .audio_queued_us
                .store((f64::from(queued) / bytes_per_us) as u64, Ordering::Relaxed);
            counters
                .audio_concealed
                .fetch_add(playout.take_concealed(), Ordering::Relaxed);
            let bursts_started = playout.take_bursts_started();
            let lead = match fed {
                Fed::Play { lead, underrun } => {
                    if underrun {
                        counters.audio_underruns.fetch_add(1, Ordering::Relaxed);
                    }
                    if bursts_started {
                        log_note = Some(LogNote::Burst {
                            queued_ms: f64::from(queued) / bytes_per_us / 1000.0,
                            target_lead_ms: (playout.target_lead() as f64) * 1000.0
                                / f64::from(rate),
                            concealed: counters.audio_concealed.load(Ordering::Relaxed),
                            underruns: counters.audio_underruns.load(Ordering::Relaxed),
                        });
                    }
                    Some(lead)
                }
                Fed::Dropped => {
                    counters.audio_dropped.fetch_add(1, Ordering::Relaxed);
                    None
                }
                Fed::Trimmed => {
                    counters.audio_dropped.fetch_add(1, Ordering::Relaxed);
                    log_note = Some(LogNote::Trimmed {
                        queued_ms: f64::from(queued) / bytes_per_us / 1000.0,
                    });
                    None
                }
                Fed::Failed => None,
            };
            if let Some(lead) = lead {
                let pcm = playout.pcm();
                if self.shared.audio_haptics_enabled.load(Ordering::Relaxed) && channels > 0 {
                    let active = &pcm[lead * channels..];
                    let frames = active.len() / channels;
                    let max_frames = haptics_mono.len().min(frames);
                    for (dst, frame) in haptics_mono[..max_frames]
                        .iter_mut()
                        .zip(active.chunks_exact(channels))
                    {
                        let sample = match channels {
                            1 => frame[0],
                            2 => (frame[0] + frame[1]) * 0.5,
                            3 => (frame[0] + frame[1] + frame[2]) / 3.0,
                            4 => (frame[0] + frame[1] + frame[2] + frame[3]) * 0.25,
                            _ => {
                                // Standard Moonlight surround order (5.1/7.1/7.1.4): FL(0), FR(1), C(2), LFE(3)...
                                (frame[0] + frame[1]) * 0.5 + frame[2] / 3.0 + frame[3] * 1.5
                            }
                        };
                        *dst = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                    }
                    haptics_frames = max_frames;
                }
                let mut routed = false;
                for headphones in &self.controller_sinks {
                    routed |= lock(headphones).headphones(&pcm[lead * channels..], channels);
                }
                if routed {
                    playout.stop();
                    sink.clear();
                    counters.audio_queued_us.store(0, Ordering::Relaxed);
                } else if !sink.is_none() {
                    sink.put(pcm);
                }
            }
        }
        // Perform non-blocking ring push and stderr logging outside SDL's audio stream and
        // playout locks so real-time audio callbacks never stall behind I/O.
        if haptics_frames > 0 {
            let sample_rate = self.haptics_sample_rate();
            self.shared.audio_haptics_ring.try_push_interleaved(
                &haptics_mono[..haptics_frames],
                1,
                sample_rate,
            );
        }
        match log_note {
            Some(LogNote::Burst {
                queued_ms,
                target_lead_ms,
                concealed,
                underruns,
            }) => {
                eprintln!(
                    "nightjar: audio: packets arrive in late bursts, keeping them to grow the cushion ({queued_ms:.1} ms queued before feed, target lead {target_lead_ms:.1} ms, concealed {concealed}, underruns {underruns})",
                );
            }
            Some(LogNote::Trimmed { queued_ms }) => {
                eprintln!(
                    "nightjar: audio: clock drift, trimmed a packet with {queued_ms:.1} ms queued",
                );
            }
            None => {}
        }
    }
}

/// An audio output, locked (`Audio::sink`).
enum Sink<'a> {
    None,
    Sdl { stream: *mut SDL_AudioStream, _locked: StreamLock },
    #[cfg(windows)]
    Wasapi(std::sync::MutexGuard<'a, super::super::wasapi::Queue>),
    #[cfg(not(windows))]
    #[allow(dead_code)]
    Unused(std::marker::PhantomData<&'a ()>),
}

impl Sink<'_> {
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Bytes waiting for the device.
    fn queued(&self) -> i32 {
        match self {
            // SAFETY: the stream is open until cleanup, which runs on this thread.
            Self::Sdl { stream, .. } => unsafe { SDL_GetAudioStreamQueued(*stream) }.max(0),
            #[cfg(windows)]
            Self::Wasapi(queue) => (queue.pcm.len() * 4) as i32,
            _ => 0,
        }
    }

    fn clear(&mut self) {
        match self {
            // SAFETY: as above.
            Self::Sdl { stream, .. } => {
                unsafe { SDL_ClearAudioStream(*stream) };
            }
            #[cfg(windows)]
            Self::Wasapi(queue) => queue.pcm.clear(),
            _ => {}
        }
    }

    fn put(&mut self, pcm: &[f32]) {
        match self {
            // SAFETY: as above; pcm is valid for the call.
            Self::Sdl { stream, .. } => {
                unsafe { SDL_PutAudioStreamData(*stream, pcm.as_ptr().cast::<c_void>(), (pcm.len() * 4) as i32) };
            }
            #[cfg(windows)]
            Self::Wasapi(queue) => queue.pcm.extend(pcm),
            _ => {}
        }
    }
}

/// Holds an audio stream's lock (none for a null stream) until dropped.
struct StreamLock(*mut SDL_AudioStream);

impl StreamLock {
    fn new(stream: *mut SDL_AudioStream) -> Self {
        // SAFETY: a non-null stream is open until cleanup, which runs on the same thread.
        if !stream.is_null() && !unsafe { SDL_LockAudioStream(stream) } {
            return Self(std::ptr::null_mut());
        }
        Self(stream)
    }
}

impl Drop for StreamLock {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: locked in new.
            unsafe { SDL_UnlockAudioStream(self.0) };
        }
    }
}

/// SDL wants more than is queued: conceal it. SDL holds the stream's lock, so this never runs
/// while `play` feeds the stream.
unsafe extern "C" fn conceal(userdata: *mut c_void, stream: *mut SDL_AudioStream, additional: i32, _total: i32) {
    if additional <= 0 {
        return;
    }
    // SAFETY: userdata is the `Arc` reference `init` leaked; it outlives the stream.
    let mut playout = lock(unsafe { &*(userdata as *const Mutex<Playout>) });
    let frame_bytes = 4 * playout.channels();
    let pcm = playout.starve(additional as usize / frame_bytes);
    if !pcm.is_empty() {
        // SAFETY: the stream is the one this callback was set on; pcm is valid for the call.
        unsafe { SDL_PutAudioStreamData(stream, pcm.as_ptr().cast::<c_void>(), (pcm.len() * 4) as i32) };
    }
}

impl AudioRenderer for Audio {
    fn init(&mut self, setup: &AudioSetup) -> Result<(), i32> {
        self.cleanup();
        use rubylight_protocol::audio_ext::{CODEC_OPUS, CODEC_PCM};
        let opus = &setup.opus;
        let channels = setup.configuration.channel_count;
        let name = nightjar_core::audio::passthrough::codec_name(setup.codec);
        let pcm_bits = setup.pcm_format.map_or(16, |fmt| fmt.bits);
        let decoder = match setup.codec {
            CODEC_PCM if pcm_bits == 24 => AudioDecoder::Pcm24 {
                channels: usize::from(channels),
            },
            CODEC_PCM => AudioDecoder::Pcm {
                channels: usize::from(channels),
            },
            CODEC_OPUS => AudioDecoder::Opus(media::OpusDecoder::new(
                opus.channel_count,
                opus.streams,
                opus.coupled_streams,
                &opus.mapping,
            )?),
            _ => {
                // Never asked for (`passthrough_codecs`): refuse rather than play noise.
                eprintln!("nightjar: audio: the stream is {name}, which this client cannot play");
                return Err(-1);
            }
        };
        if setup.codec == CODEC_PCM {
            eprintln!("nightjar: audio: PCM passthrough, {channels} channels, {pcm_bits}-bit, {} ms packets", setup.packet_duration_ms);
        } else if self.passthrough != 0 {
            eprintln!("nightjar: audio: the PC did not offer PCM audio for {channels} channels; playing Opus");
            self.shared.notify(Notice::PassthroughOpus);
        }
        let channels = decoder.channels();
        let sample_rate = if setup.codec == CODEC_PCM
            && let Some(fmt) = setup.pcm_format
        {
            fmt.rate_hz
        } else if setup.opus.sample_rate > 0 {
            setup.opus.sample_rate
        } else {
            48_000
        };
        let bit_depth = if setup.codec == CODEC_PCM {
            pcm_bits
        } else {
            32
        };
        self.shared.counters.audio_codec.store(setup.codec, Ordering::Relaxed);
        self.shared.counters.audio_sample_rate.store(sample_rate, Ordering::Relaxed);
        self.shared.counters.audio_bit_depth.store(bit_depth, Ordering::Relaxed);
        self.shared.counters.audio_bytes.store(0, Ordering::Relaxed);
        self.channels = channels;
        self.sample_rate = sample_rate;
        self.last_device_gen = self.shared.audio_devices_changed.load(Ordering::Acquire);
        #[cfg(windows)]
        if channels == super::super::wasapi::CHANNELS {
            self.init_wasapi(decoder, setup.samples_per_frame as usize);
            self.shared.counters.audio_channels.store(channels as u64, Ordering::Relaxed);
            return Ok(());
        }
        let spec = SDL_AudioSpec {
            format: SDL_AUDIO_F32,
            channels: channels as i32,
            freq: sample_rate as i32,
        };
        // SAFETY: SDL's audio subsystem is initialised; the spec outlives the call. The
        // callback's reference is released in cleanup, after the stream is destroyed.
        let device_id = if self.output_device.trim().is_empty() {
            SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK
        } else {
            resolve_playback_device(&self.output_device, &playback_devices())
        };
        unsafe {
            self.stream = SDL_OpenAudioDeviceStream(
                device_id,
                &spec,
                None,
                std::ptr::null_mut(),
            );
            if self.stream.is_null() {
                // No audio device: keep streaming without sound, said once as a toast.
                self.note_no_output();
                self.playout = Some(Arc::new(Mutex::new(Playout::with_sample_rate(
                    decoder,
                    sample_rate,
                    setup.samples_per_frame as usize,
                    0,
                ))));
                return Ok(());
            }
            self.opened_device_id = device_id;
            // How much the device takes at once: the cushion led with must cover it.
            let playout = Arc::new(Mutex::new(Playout::with_sample_rate(
                decoder,
                sample_rate,
                setup.samples_per_frame as usize,
                sdl_device_frames(self.stream, sample_rate),
            )));
            self.playout = Some(playout.clone());
            self.callback = Arc::into_raw(playout);
            if !SDL_SetAudioStreamGetCallback(self.stream, Some(conceal), self.callback as *mut c_void) {
                eprintln!("nightjar: late audio plays silence, not concealment ({})", crate::sdl::error());
                lock(&*self.callback).without_requests();
            }
            SDL_ResumeAudioStreamDevice(self.stream);
        }
        self.shared
            .counters
            .audio_channels
            .store(channels as u64, Ordering::Relaxed);
        Ok(())
    }

    fn play(&mut self, packet: Option<&[u8]>) {
        if let Some(bytes) = packet {
            self.shared.counters.audio_bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        self.maybe_reopen_on_hotplug();
        let Some(playout) = self.playout.as_ref().cloned() else {
            return;
        };
        // Snapshot controller sinks before acquiring `sink`/`playout` locks so we never hold
        // audio playout/stream locks across `shared.controller_audio`.
        self.controller_sinks.clear();
        if self.shared.controller_audio.has_any() {
            let guard = lock(&self.shared.controller_audio);
            self.controller_sinks
                .extend(guard.iter().filter_map(std::sync::Weak::upgrade));
        }
        self.play_locked(packet, &playout);
        self.controller_sinks.clear();
    }

    fn cleanup(&mut self) {
        // Joins the render thread, which then holds no reference to the playout.
        #[cfg(windows)]
        drop(self.wasapi.take());
        if !self.stream.is_null() {
            // SAFETY: opened in init, destroyed once; the callback cannot run after this.
            unsafe { SDL_DestroyAudioStream(self.stream) };
            self.stream = std::ptr::null_mut();
        }
        if !self.callback.is_null() {
            // SAFETY: leaked by init with Arc::into_raw, released once.
            drop(unsafe { Arc::from_raw(self.callback) });
            self.callback = std::ptr::null();
        }
        self.playout = None;
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[cfg(test)]
mod drop_tests {
    use super::*;

    #[test]
    fn drop_reclaims_leaked_callback_playout_when_cleanup_was_never_called() {
        let shared = Shared::new(Arc::new(|| {}), 4);
        let playout = Arc::new(Mutex::new(Playout::new(AudioDecoder::Pcm { channels: 2 }, 5, 0)));
        let weak = Arc::downgrade(&playout);
        let mut audio = Audio::new(shared, 0, String::new());
        audio.playout = Some(playout.clone());
        audio.callback = Arc::into_raw(playout);
        assert_eq!(weak.strong_count(), 2, "playout plus leaked callback reference");

        drop(audio);
        assert_eq!(weak.strong_count(), 0, "Drop must release callback Arc::into_raw");
    }

    #[test]
    fn cleanup_and_drop_are_idempotent() {
        let shared = Shared::new(Arc::new(|| {}), 4);
        let playout = Arc::new(Mutex::new(Playout::new(AudioDecoder::Pcm { channels: 2 }, 5, 0)));
        let weak = Arc::downgrade(&playout);
        let mut audio = Audio::new(shared, 0, String::new());
        audio.playout = Some(playout.clone());
        audio.callback = Arc::into_raw(playout);

        audio.cleanup();
        assert_eq!(weak.strong_count(), 0);
        assert!(audio.callback.is_null());
        assert!(audio.stream.is_null());
        assert!(audio.playout.is_none());

        // Calling cleanup again and then dropping must not double-free.
        audio.cleanup();
        drop(audio);
        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn hires_pcm24_decodes_signed_samples_and_scales_96khz_playout() {
        let mut decoder = AudioDecoder::Pcm24 { channels: 2 };
        // +0.5 (+4194304 = 0x400000 -> [0x00, 0x00, 0x40]) and -1.0 (-8388608 = 0x800000 -> [0x00, 0x00, 0x80])
        let packet = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80];
        let mut out = [0.0f32; 4];
        assert_eq!(decoder.decode(Some(&packet), &mut out), 1);
        assert!((out[0] - 0.5).abs() < 1e-6, "got {}", out[0]);
        assert!((out[1] - (-1.0)).abs() < 1e-6, "got {}", out[1]);

        // Stereo 24-bit Hi-Res PCM carries 200 frames/packet (1200 bytes) on the wire.
        let mut playout = Playout::with_sample_rate(AudioDecoder::Pcm24 { channels: 2 }, 96_000, 200, 0);
        let wire_pkt = vec![0u8; 200 * 2 * 3];
        let fed = playout.packet(Some(&wire_pkt), 0);
        // 10 ms lead at 96 kHz = 960 frames, plus 200 decoded frames = 1160 frames (2320 samples).
        assert_eq!(fed, Fed::Play { lead: 960, underrun: false });
        assert_eq!(playout.pcm().len(), (960 + 200) * 2);
    }

    #[test]
    fn hires_714_wasapi_resampler_converts_all_hires_rates_to_48khz() {
        for (src_rate, packet_frames) in [(44_100u32, 220usize), (88_200, 220), (96_000, 200)] {
            let channels = 12usize;
            let decoder = AudioDecoder::Pcm24 { channels }.with_target_rate(src_rate, WASAPI_RATE);
            let scaled = scaled_frame_samples(src_rate, WASAPI_RATE, packet_frames);
            let mut playout = Playout::with_sample_rate(decoder, WASAPI_RATE, scaled, 0);

            // Feed 10 packets of a +0.5 constant ramp (each channel constant +0.5 -> [0x00, 0x00, 0x40])
            // and verify WASAPI receives valid 48 kHz frames at expected scaled rate without clipping.
            let mut pkt = Vec::with_capacity(packet_frames * channels * 3);
            for _ in 0..packet_frames * channels {
                pkt.extend_from_slice(&[0x00, 0x00, 0x40]);
            }
            let mut total_out_frames = 0usize;
            for i in 0..10 {
                let fed = playout.packet(Some(&pkt), if i == 0 { 0 } else { 480 });
                let lead = match fed {
                    Fed::Play { lead, .. } => lead,
                    other => panic!("{src_rate} Hz packet {i} unexpected status: {other:?}"),
                };
                let pcm = &playout.pcm()[lead * channels..];
                assert!(!pcm.is_empty());
                assert!(pcm.iter().all(|&s| (s - 0.5).abs() < 1e-4));
                total_out_frames += pcm.len() / channels;
            }
            let expected = (10 * packet_frames) * WASAPI_RATE as usize / src_rate as usize;
            assert!(
                total_out_frames.abs_diff(expected) <= 2,
                "{src_rate} Hz resampled {total_out_frames} vs expected ~{expected}"
            );
        }
    }

    #[test]
    fn resampler_phase_stays_clamped_after_output_truncation() {
        let mut decoder = AudioDecoder::Pcm { channels: 1 }.with_target_rate(96_000, 48_000);
        // 100 s16le frames at +0.5 (16384 = 0x4000), fed into a 10-frame buffer to force early truncation.
        let pkt: Vec<u8> = std::iter::repeat_n([0x00u8, 0x40], 100).flatten().collect();
        let mut tiny_out = [0.0f32; 10];
        assert_eq!(decoder.decode(Some(&pkt), &mut tiny_out), 10);
        if let AudioDecoder::Resample { phase, .. } = &decoder {
            assert!(
                *phase >= -1.0,
                "phase must never fall below -1.0, got {phase}"
            );
        }
        // Next packet steps from 0.25 to 0.75: if phase were < -1.0, interpolation would extrapolate
        // well outside [0.25, 0.75].
        let next_pkt: Vec<u8> = (0..100)
            .flat_map(|i| {
                let sample = if i == 0 { 8192i16 } else { 24576i16 };
                sample.to_le_bytes()
            })
            .collect();
        let mut full_out = [0.0f32; 128];
        let frames = decoder.decode(Some(&next_pkt), &mut full_out) as usize;
        assert!(frames > 0);
        assert!(
            full_out[..frames]
                .iter()
                .all(|&s| (0.24..=0.76).contains(&s)),
            "truncated resampler phase extrapolated out of bounds: {:?}",
            &full_out[..frames.min(8)]
        );
    }
}
