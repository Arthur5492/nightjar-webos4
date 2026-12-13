//! webOS 4's media path behind [`crate::ndl`]'s call table. That webOS has NDL DirectMedia v1, whose
//! video is H.264 only, so the picture goes to LG's Starfish media pipeline (`libplayerAPIs`: H.264,
//! HEVC and HDR10) and the sound to NDL v1's PCM output. The pair is the one moonlight-tv runs on
//! webOS 4: ss4s's `smp-webos4` for video with `ndl-webos4` for audio.
//!
//! Starfish is a C++ class; its methods are opened by their mangled names. The declarations follow
//! webosbrew's `StarfishMediaAPIs.h`, `AcbAPI.h` and `NDL_directmedia_v1.h`. The app switching
//! control block (ACB) ties the pipeline's picture to the app's video plane.

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_void};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use libloading::Library;
use serde_json::{Value, json};

use crate::logf;
use crate::ndl::{Api, DataInfo, HdrInfo, LoadCallback, VIDEO_H264, VIDEO_H265};

/// Room for a `StarfishMediaAPIs`, whose size differs between firmwares (some 300 bytes);
/// webosbrew's header reserves 4 KiB.
#[repr(C, align(16))]
struct PlayerStorage([u8; 8192]);

/// The `std::string` a method returns by value (libstdc++'s C++11 ABI, 24 bytes on the TV).
#[repr(C)]
struct CxxString {
    data: *mut u8,
    len: usize,
    local: [u64; 2],
}

// The pipeline events Nightjar acts on (`PF_EVENT_T`).
/// A picture is ready, with the time its frame was fed under (`video_play`'s `pts`).
const EVENT_FRAME_READY: c_int = 0x00;
const EVENT_VIDEO_INFO: c_int = 0x04;
const EVENT_INT_ERROR: c_int = 0x12;
const EVENT_STR_ERROR: c_int = 0x13;
const EVENT_LOAD_COMPLETED: c_int = 0x16;

const ACB_PLAYER_TYPE_MSE: c_int = 10;
const ACB_SINK_MAIN: c_int = 0;
const ACB_APP_FOREGROUND: c_int = 1;
const ACB_PLAY_UNLOADED: c_int = 0;
const ACB_PLAY_LOADED: c_int = 1;
const ACB_PLAY_PLAYING: c_int = 2;

const ES_VIDEO: u32 = 1;

/// The transports to try in order on this TV. Realtek's H.264 decoder has a low-delay mode (43 ms to
/// 10 ms at 1080p60) that LG turns on for AirPlay only, whose transport refuses HEVC; on its HEVC
/// decoder the mode changes nothing. Other makers' pipelines keep the transport ss4s uses.
fn transports(kernel: &str, codec: Codec) -> &'static [&'static str] {
    match (realtek(kernel), codec) {
        (true, Codec::H264) => &["AIRPLAY-ES-PLAYER", "BUFFERSTREAM"],
        _ => &["BUFFERSTREAM"],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Codec {
    H264,
    H265,
}

impl Codec {
    /// The pipeline's name for it.
    fn name(self) -> &'static str {
        match self {
            Codec::H264 => "H264",
            Codec::H265 => "H265",
        }
    }

    /// What ends a frame on Realtek TVs, so that it does not wait for the next one to arrive.
    ///
    /// Their parser passes a frame on when it sees the next one begin: an access unit delimiter
    /// says so at once. Their HEVC decoder holds one more frame, and of the NAL units a stream may
    /// carry only an end of sequence makes it let go. Each wait is one frame, 17 ms at 60 fps. The
    /// standard wants a key frame after an end of sequence; this decoder passes on every frame
    /// without one and reports none corrupted.
    fn frame_end(self) -> &'static [u8] {
        match self {
            Codec::H264 => &[0, 0, 0, 1, 0x09, 0xf0],
            Codec::H265 => &[0, 0, 0, 1, 0x48, 0x01, 0, 0, 0, 1, 0x46, 0x01, 0x50],
        }
    }

    fn is_delimiter(self, header: u8) -> bool {
        match self {
            Codec::H264 => header & 0x1f == 9,
            Codec::H265 => (header >> 1) & 0x3f == 35,
        }
    }

    /// `frame` without a delimiter of its own in front: the frame before it already ended in one.
    fn without_delimiter(self, frame: &[u8]) -> &[u8] {
        let Some(start) = frame.iter().take(4).position(|&b| b == 1) else { return frame };
        let coded = start >= 2 && frame[..start].iter().all(|&b| b == 0);
        if !coded || !frame.get(start + 1).is_some_and(|&h| self.is_delimiter(h)) {
            return frame;
        }
        // A NAL unit never ends in a zero byte, so one before the next start code belongs to that.
        let body = start + 1;
        match frame[body..].windows(3).position(|w| w == [0, 0, 1]) {
            Some(at) => {
                let next = body + at;
                &frame[if frame[next - 1] == 0 { next - 1 } else { next }..]
            }
            None => frame,
        }
    }
}

/// ACB's request for the panel's own low-delay mode, as LG's cloud gaming and AirPlay make it.
const PANEL_LOW_DELAY: &CStr = c"{\"lowDelayMode\":true}";
const PANEL_NORMAL_DELAY: &CStr = c"{\"lowDelayMode\":false}";

/// How long a load may take to report itself complete before frames are fed anyway.
const LOAD_TIMEOUT: Duration = Duration::from_secs(3);

/// `NDL_DIRECTAUDIO_DATA_INFO_T`.
#[repr(C)]
struct AudioOpen {
    channels: c_uint,
    bits: c_uint,
    no_delay_mode: c_int,
    no_delay_upper_ms: c_int,
    no_delay_lower_ms: c_int,
    channel: c_int,
    source: c_int,
    frequency: c_int,
}

const NDL1_NO_DELAY_CUSTOM: c_int = 1;
const NDL1_CHANNEL_MAIN: c_int = 0;
const NDL1_SOURCE_PCM: c_int = 1;
const NDL1_48_KHZ: c_int = 10;

type Player = *mut PlayerStorage;
type PlayerEvent = extern "C" fn(c_int, i64, *const c_char, *mut c_void);
type AcbEvent = extern "C" fn(c_long, c_long, c_long, c_long, c_long, *const c_char);
type PlayerCall = unsafe extern "C" fn(Player) -> bool;

struct Libs {
    _ndl: Library,
    _player: Library,
    _acb: Library,

    ndl_init: unsafe extern "C" fn(*const c_char, Option<extern "C" fn(*const c_char)>) -> c_int,
    ndl_quit: unsafe extern "C" fn() -> c_int,
    ndl_error: unsafe extern "C" fn() -> *const c_char,
    audio_open: unsafe extern "C" fn(*mut AudioOpen) -> c_int,
    audio_close: unsafe extern "C" fn() -> c_int,
    audio_play: unsafe extern "C" fn(*mut c_void, c_uint) -> c_int,

    create: unsafe extern "C" fn(Player, *const c_char),
    destroy: unsafe extern "C" fn(Player),
    media_id: unsafe extern "C" fn(Player) -> *const c_char,
    load: unsafe extern "C" fn(Player, *const c_char, PlayerEvent, *mut c_void) -> bool,
    /// Returns a `std::string`: the caller passes where to build it before `this`.
    feed: unsafe extern "C" fn(*mut CxxString, Player, *const c_char),
    play: PlayerCall,
    push_eos: PlayerCall,
    unload: PlayerCall,
    notify_foreground: PlayerCall,
    set_hdr_info: Option<unsafe extern "C" fn(Player, *const c_char) -> bool>,
    render_queue: Option<unsafe extern "C" fn(Player, *mut c_int) -> bool>,
    /// libstdc++'s `operator delete`, for a returned string's heap buffer.
    cxx_delete: unsafe extern "C" fn(*mut c_void),

    acb_create: unsafe extern "C" fn() -> c_long,
    acb_initialize: unsafe extern "C" fn(c_long, c_int, *const c_char, AcbEvent) -> bool,
    acb_destroy: unsafe extern "C" fn(c_long),
    acb_set_media_id: unsafe extern "C" fn(c_long, *const c_char) -> bool,
    acb_set_sink_type: unsafe extern "C" fn(c_long, c_int) -> bool,
    acb_set_state: unsafe extern "C" fn(c_long, c_int, c_int, *mut c_long) -> c_int,
    acb_set_video_data: unsafe extern "C" fn(c_long, *const c_char, *mut c_long) -> c_int,
    acb_set_window:
        unsafe extern "C" fn(c_long, c_long, c_long, c_long, c_long, bool, *mut c_long) -> c_int,
    acb_set_low_delay: Option<unsafe extern "C" fn(c_long, *const c_char, *mut c_long) -> c_int>,
}

static LIBS: OnceLock<Libs> = OnceLock::new();
static APP_ID: Mutex<Option<CString>> = Mutex::new(None);

/// The loaded pipeline. Feeding, HDR and the load itself take this lock.
struct Stream {
    player: Player,
    acb: c_long,
    started: Instant,
    playing: bool,
    audio: bool,
    fed: u64,
    refused: u64,
    /// The codec whose frames get a [`Codec::frame_end`], and the buffer they are put together in.
    ending: Option<Codec>,
    frame: Vec<u8>,
}

// SAFETY: the pipeline is used under `STREAM`'s lock from one thread at a time, as ss4s does.
unsafe impl Send for Stream {}

static STREAM: Mutex<Option<Stream>> = Mutex::new(None);

/// How long after it was fed the pipeline reported each picture ready.
#[derive(Clone, Copy, Default)]
pub struct Delay {
    pub reports: u32,
    sum_ms: f32,
    pub min_ms: f32,
    pub max_ms: f32,
}

impl Delay {
    /// `now` and `pts` in nanoseconds since the load; a time outside the stream is no frame's.
    fn add(&mut self, now: i64, pts: i64) {
        if pts <= 0 || pts > now {
            return;
        }
        let ms = (now - pts) as f32 / 1_000_000.0;
        self.min_ms = if self.reports == 0 { ms } else { self.min_ms.min(ms) };
        self.max_ms = self.max_ms.max(ms);
        self.sum_ms += ms;
        self.reports += 1;
    }

    pub fn average_ms(&self) -> f32 {
        self.sum_ms / self.reports.max(1) as f32
    }
}

/// The times the last frames were fed under, for the reports that name a frame by the one before it.
#[derive(Default)]
struct Fed(VecDeque<i64>);

impl Fed {
    /// About a second of frames; a picture takes far less.
    const KEPT: usize = 64;

    fn push(&mut self, pts: i64) {
        if self.0.len() == Self::KEPT {
            self.0.pop_front();
        }
        self.0.push_back(pts);
    }

    /// The frame after the one fed under `pts`.
    fn after(&self, pts: i64) -> Option<i64> {
        match self.0.partition_point(|&fed| fed <= pts) {
            0 => None,
            next => self.0.get(next).copied(),
        }
    }
}

/// The delay since the last call, from a frame fed to its picture decoded; None where the pipeline reported no picture.
pub fn take_delay() -> Option<Delay> {
    let delay = std::mem::take(&mut lock(&EVENTS).delay);
    (delay.reports > 0).then_some(delay)
}

/// What the pipeline's own thread reports. It is never locked across a call into the pipeline, so
/// an unload that waits for that thread cannot deadlock with it.
struct Events {
    /// Counts loads, and is each load's callback argument: a late event of an earlier one is dropped.
    load: usize,
    completed: bool,
    failed: bool,
    hdr: bool,
    /// The event kinds this load has logged, one bit each.
    seen: u64,
    /// When the load began, which frames' times count from.
    started: Option<Instant>,
    /// Whether frames carry a [`Codec::frame_end`]. The pipeline times a frame by its first byte,
    /// which is then the delimiter fed with the frame before.
    frames_end: bool,
    times: Fed,
    /// The delay since the statistics last read it, and since the log last told it.
    delay: Delay,
    logged: Delay,
    logged_at: Option<Instant>,
    /// The current load's ACB, 0 for none.
    acb: c_long,
}

impl Events {
    const fn new(load: usize, acb: c_long, started: Option<Instant>) -> Self {
        const NONE: Delay = Delay { reports: 0, sum_ms: 0.0, min_ms: 0.0, max_ms: 0.0 };
        Self {
            load,
            completed: false,
            failed: false,
            hdr: false,
            seen: 0,
            started,
            frames_end: false,
            times: Fed(VecDeque::new()),
            delay: NONE,
            logged: NONE,
            logged_at: started,
            acb,
        }
    }
}

static EVENTS: Mutex<Events> = Mutex::new(Events::new(0, 0, None));
static EVENT: Condvar = Condvar::new();

/// The last failure, for `NDL_DirectMediaGetError`'s place in the call table.
static LAST_ERROR: AtomicPtr<c_char> = AtomicPtr::new(std::ptr::null_mut());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn fail(message: &'static CStr) -> c_int {
    LAST_ERROR.store(message.as_ptr().cast_mut(), Ordering::Relaxed);
    -1
}

fn open(names: &[&str]) -> Result<Library, String> {
    let mut last = String::new();
    for name in names {
        // SAFETY: loading one of the TV's own media libraries runs only its initialisers.
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last = e.to_string(),
        }
    }
    Err(last)
}

/// The call table for a TV whose NDL (`ndl`) is the first version.
pub fn api(ndl: Library) -> Result<Api, String> {
    let player = open(&["libplayerAPIs.so.1", "libplayerAPIs.so"])
        .map_err(|e| format!("The TV's media pipeline (Starfish) could not be opened: {e}"))?;
    let acb = open(&["libAcbAPI.so.1", "libAcbAPI.so"])
        .map_err(|e| format!("The TV's app control (ACB) could not be opened: {e}"))?;
    // SAFETY: the exports with the signatures documented above.
    let libs = unsafe {
        macro_rules! need {
            ($lib:ident, $sym:literal) => {
                *$lib.get($sym).map_err(|e| format!("webOS 4 media lacks {}: {e}", stringify!($sym)))?
            };
        }
        Libs {
            ndl_init: need!(ndl, b"NDL_DirectMediaInit\0"),
            ndl_quit: need!(ndl, b"NDL_DirectMediaQuit\0"),
            ndl_error: need!(ndl, b"NDL_DirectMediaGetError\0"),
            audio_open: need!(ndl, b"NDL_DirectAudioOpen\0"),
            audio_close: need!(ndl, b"NDL_DirectAudioClose\0"),
            audio_play: need!(ndl, b"NDL_DirectAudioPlay\0"),
            create: need!(player, b"_ZN17StarfishMediaAPIsC1EPKc\0"),
            destroy: need!(player, b"_ZN17StarfishMediaAPIsD1Ev\0"),
            media_id: need!(player, b"_ZN17StarfishMediaAPIs10getMediaIDEv\0"),
            load: need!(player, b"_ZN17StarfishMediaAPIs4LoadEPKcPFvixS1_PvES2_\0"),
            feed: need!(player, b"_ZN17StarfishMediaAPIs4FeedB5cxx11EPKc\0"),
            play: need!(player, b"_ZN17StarfishMediaAPIs4PlayEv\0"),
            push_eos: need!(player, b"_ZN17StarfishMediaAPIs7pushEOSEv\0"),
            unload: need!(player, b"_ZN17StarfishMediaAPIs6UnloadEv\0"),
            notify_foreground: need!(player, b"_ZN17StarfishMediaAPIs16notifyForegroundEv\0"),
            set_hdr_info: player.get(b"_ZN17StarfishMediaAPIs10setHdrInfoEPKc\0").ok().map(|f| *f),
            render_queue: player
                .get(b"_ZN17StarfishMediaAPIs25getVideoRenderQueueLengthERi\0")
                .ok()
                .map(|f| *f),
            // Found through the library's own dependency on libstdc++.
            cxx_delete: need!(player, b"_ZdlPv\0"),
            acb_create: need!(acb, b"AcbAPI_create\0"),
            acb_initialize: need!(acb, b"AcbAPI_initialize\0"),
            acb_destroy: need!(acb, b"AcbAPI_destroy\0"),
            acb_set_media_id: need!(acb, b"AcbAPI_setMediaId\0"),
            acb_set_sink_type: need!(acb, b"AcbAPI_setSinkType\0"),
            acb_set_state: need!(acb, b"AcbAPI_setState\0"),
            acb_set_video_data: need!(acb, b"AcbAPI_setMediaVideoData\0"),
            acb_set_window: need!(acb, b"AcbAPI_setDisplayWindow\0"),
            acb_set_low_delay: acb.get(b"AcbAPI_setLowDelayModeEx\0").ok().map(|f| *f),
            _ndl: ndl,
            _player: player,
            _acb: acb,
        }
    };
    let hdr = libs.set_hdr_info.is_some();
    let render_queue = libs.render_queue.is_some();
    logf!(
        "media: webOS 4 path (Starfish video, NDL v1 audio), HDR metadata call {hdr}, render queue {render_queue}"
    );
    let _ = LIBS.set(libs);
    Ok(Api {
        _lib: None,
        init,
        quit: Some(quit),
        get_error,
        load,
        unload,
        video_play,
        audio_play,
        set_hdr_info: Some(set_hdr_info),
        render_buffer_length: render_queue
            .then_some(render_buffer_length as unsafe extern "C" fn(*mut c_int) -> c_int),
        audio_support_multichannel: None,
        has_register_callback: false,
        webos4: true,
    })
}

unsafe extern "C" fn get_error() -> *const c_char {
    let last = LAST_ERROR.load(Ordering::Relaxed).cast_const();
    match LIBS.get() {
        // SAFETY: a plain call that returns NDL's own string, or null.
        Some(libs) if last.is_null() => unsafe { (libs.ndl_error)() },
        _ => last,
    }
}

unsafe extern "C" fn init(app_id: *const c_char) -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    LAST_ERROR.store(std::ptr::null_mut(), Ordering::Relaxed);
    // SAFETY: `Ndl::init` passes a valid C string, which NDL copies.
    unsafe {
        *lock(&APP_ID) = Some(CStr::from_ptr(app_id).to_owned());
        (libs.ndl_init)(app_id, None)
    }
}

unsafe extern "C" fn quit() -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    // SAFETY: a plain call; `Ndl` unloads first.
    unsafe { (libs.ndl_quit)() }
}

/// Runs on the pipeline's own thread. `load` is the load's number, not a pointer.
extern "C" fn player_event(kind: c_int, value: i64, text: *const c_char, load: *mut c_void) {
    let mut events = lock(&EVENTS);
    if events.load != load as usize {
        return;
    }
    let text = if text.is_null() {
        String::new()
    } else if matches!(kind, EVENT_VIDEO_INFO | EVENT_STR_ERROR) {
        // SAFETY: the string events carry a C string for the length of the call.
        unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
    } else {
        String::new()
    };
    let bit = 1u64.checked_shl(kind as u32).unwrap_or(0);
    if events.seen & bit == 0 {
        events.seen |= bit;
        logf!("starfish: event 0x{kind:02x} value {value}");
    }
    match kind {
        EVENT_FRAME_READY => {
            let Some(started) = events.started else { return };
            let now = started.elapsed().as_nanos() as i64;
            let fed = if events.frames_end { events.times.after(value) } else { Some(value) };
            let Some(fed) = fed else { return };
            events.delay.add(now, fed);
            events.logged.add(now, fed);
            if events.logged_at.is_none_or(|at| at.elapsed() >= Duration::from_secs(10)) {
                let d = std::mem::take(&mut events.logged);
                events.logged_at = Some(Instant::now());
                logf!(
                    "starfish: frame to decoded picture over 10 s: {} reports, average {:.0} min {:.0} max {:.0} ms",
                    d.reports,
                    d.average_ms(),
                    d.min_ms,
                    d.max_ms
                );
            }
        }
        EVENT_LOAD_COMPLETED => {
            events.completed = true;
            EVENT.notify_all();
        }
        EVENT_INT_ERROR | EVENT_STR_ERROR => {
            logf!("starfish: error event 0x{kind:02x} value {value} {text}");
            events.failed = true;
            EVENT.notify_all();
        }
        EVENT_VIDEO_INFO if events.acb != 0 => {
            let Some(info) = video_data(&text, events.hdr) else {
                logf!("starfish: unreadable video info: {text}");
                return;
            };
            logf!("starfish: video info {info}");
            if let (Some(libs), Ok(info)) = (LIBS.get(), CString::new(info)) {
                let mut task: c_long = 0;
                // SAFETY: a live ACB (unload clears `acb` under this lock before it destroys it)
                // and a C string ACB copies.
                unsafe { (libs.acb_set_video_data)(events.acb, info.as_ptr(), &mut task) };
            }
        }
        _ => {}
    }
}

extern "C" fn acb_event(
    _acb: c_long,
    _task: c_long,
    _kind: c_long,
    _app_state: c_long,
    _play_state: c_long,
    _reply: *const c_char,
) {
}

/// The pipeline's description of the picture for ACB, which switches the panel to HDR by `hdrType`;
/// the pipeline leaves that out for metadata sent beside the stream.
fn video_data(info: &str, hdr: bool) -> Option<String> {
    let mut info: Value = serde_json::from_str(info).ok()?;
    if hdr && let Some(video) = info.get_mut("video").and_then(Value::as_object_mut) {
        video.entry("hdrType").or_insert_with(|| json!("HDR10"));
    }
    Some(info.to_string())
}

/// The load request, as ss4s's `smp-webos4` builds it. `WEBRTC` is the pipeline's low-latency mode.
fn load_payload(app_id: &str, codec: &str, width: i32, height: i32, transport: &str) -> String {
    json!({
        "args": [{
            "mediaTransportType": transport,
            "option": {
                "appId": app_id,
                "externalStreamingInfo": {
                    "contents": {
                        "codec": { "video": codec },
                        "esInfo": {
                            "pauseAtDecodeTime": true,
                            "ptsToDecode": 0,
                            // LG's spelling.
                            "seperatedPTS": true,
                        },
                        "format": "RAW",
                        "provider": "Chrome",
                    },
                    "streamQualityInfo": true,
                    "audioSync": true,
                    "streamQualityInfoCorruptedFrame": true,
                    "streamQualityInfoNonFlushable": true,
                    "restartStreaming": false,
                    "bufferingCtrInfo": {
                        "bufferMaxLevel": 0,
                        "bufferMinLevel": 0,
                        "preBufferByte": 0,
                        "qBufferLevelAudio": 0,
                        "qBufferLevelVideo": 0,
                        "srcBufferLevelAudio": { "minimum": 1, "maximum": 32768 },
                        "srcBufferLevelVideo": { "minimum": 1, "maximum": 1_048_576 },
                    },
                },
                "transmission": { "contentsType": "WEBRTC" },
                "needAudio": false,
                "queryPosition": false,
                "lowDelayMode": true,
                "adaptiveStreaming": {
                    "audioOnly": false,
                    "maxWidth": width,
                    "maxHeight": height,
                    "maxFrameRate": 60.0,
                },
            },
        }],
    })
    .to_string()
}

/// The device through which Realtek's K3LP and K5LP pipelines map video memory.
const VIDEO_MEMORY: &str = "/dev/rtkmem";

fn kernel() -> String {
    std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default()
}

fn realtek(kernel: &str) -> bool {
    kernel.contains(".k5lp.") || kernel.contains(".k3lp.")
}

/// webOS's sandbox for sideloaded apps leaves this device out on those chips. The pipeline then
/// never returns from its load (its error path takes a lock it already holds) and NDL's audio
/// output crashes, so neither may start. ss4s makes the same check.
fn video_memory_blocked() -> bool {
    realtek(&kernel())
        && std::fs::OpenOptions::new().read(true).write(true).open(VIDEO_MEMORY).is_err()
}

/// Opens a pipeline over `transport` and waits until it takes frames.
fn open_player(
    libs: &Libs,
    app_id: &CStr,
    codec: Codec,
    (width, height): (i32, i32),
    transport: &str,
) -> Result<Stream, &'static CStr> {
    let codec = codec.name();
    let Ok(payload) = CString::new(load_payload(
        &app_id.to_string_lossy(),
        codec,
        width,
        height,
        transport,
    )) else {
        return Err(c"invalid load request");
    };

    // SAFETY: plain calls; `app_id` outlives `initialize`.
    let acb = unsafe {
        let acb = (libs.acb_create)();
        if acb == 0 {
            return Err(c"ACB could not start");
        }
        if !(libs.acb_initialize)(acb, ACB_PLAYER_TYPE_MSE, app_id.as_ptr(), acb_event) {
            (libs.acb_destroy)(acb);
            return Err(c"ACB refused the app");
        }
        acb
    };
    let started = Instant::now();
    let number = {
        let mut events = lock(&EVENTS);
        let load = events.load.wrapping_add(1).max(1);
        *events = Events::new(load, acb, Some(started));
        load
    };
    // SAFETY: zeroed storage larger than the object, at its final address before construction.
    let player = unsafe {
        let player = Box::into_raw(Box::new(PlayerStorage([0; 8192])));
        (libs.create)(player, std::ptr::null());
        player
    };
    let loaded = Stream { player, acb, started, playing: false, audio: false, fed: 0, refused: 0, ending: None, frame: Vec::new() };

    // SAFETY: a constructed player and a live ACB; the C strings outlive the calls.
    let accepted = unsafe {
        (libs.notify_foreground)(player);
        let id = (libs.media_id)(player);
        if !id.is_null() {
            (libs.acb_set_media_id)(acb, id);
        }
        (libs.load)(player, payload.as_ptr(), player_event, number as *mut c_void)
    };
    if !accepted {
        close(libs, loaded);
        return Err(c"the media pipeline refused the stream");
    }
    let mut task: c_long = 0;
    // SAFETY: as above.
    unsafe {
        (libs.acb_set_window)(acb, 0, 0, c_long::from(width), c_long::from(height), true, &mut task);
    }
    let (completed, failed) = {
        let (events, _) = EVENT
            .wait_timeout_while(lock(&EVENTS), LOAD_TIMEOUT, |e| !e.completed && !e.failed)
            .unwrap_or_else(PoisonError::into_inner);
        (events.completed, events.failed)
    };
    if failed && !completed {
        close(libs, loaded);
        return Err(c"the media pipeline failed to load the stream");
    }
    logf!(
        "starfish: {width}x{height} {codec} loaded as {transport} in {} ms{}",
        loaded.started.elapsed().as_millis(),
        if completed { "" } else { " (no completion reported)" }
    );
    // SAFETY: as above.
    unsafe {
        (libs.acb_set_sink_type)(acb, ACB_SINK_MAIN);
        (libs.acb_set_state)(acb, ACB_APP_FOREGROUND, ACB_PLAY_LOADED, &mut task);
        (libs.play)(player);
    }
    Ok(loaded)
}

unsafe extern "C" fn load(info: *mut DataInfo, _callback: Option<LoadCallback>) -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    if video_memory_blocked() {
        logf!("starfish: refused, the app's sandbox has no {VIDEO_MEMORY}");
        return fail(c"webOS keeps this app from the video decoder (/dev/rtkmem is blocked)");
    }
    // SAFETY: `Ndl::try_load` passes a complete `DataInfo` that outlives the call.
    let (video, pcm_channels) = unsafe { ((*info).video, (*info).pcm_channels()) };
    let codec = match video.kind {
        VIDEO_H264 => Codec::H264,
        VIDEO_H265 => Codec::H265,
        _ => return fail(c"this TV decodes H.264 and HEVC only"),
    };
    let Some(channels @ 1..=2) = pcm_channels else {
        return fail(c"this TV takes stereo PCM only");
    };
    let Some(app_id) = lock(&APP_ID).clone() else {
        return fail(c"not initialised");
    };
    let mut stream = lock(&STREAM);
    if stream.is_some() {
        return fail(c"a stream is already loaded");
    }
    let mut opened = Err(c"the media pipeline refused the stream");
    let kernel = kernel();
    for transport in transports(&kernel, codec) {
        opened = open_player(libs, &app_id, codec, (video.width, video.height), transport);
        match &opened {
            Ok(_) => break,
            Err(e) => logf!("starfish: {transport}: {}", e.to_string_lossy()),
        }
    }
    let mut loaded = match opened {
        Ok(loaded) => loaded,
        Err(e) => return fail(e),
    };
    loaded.ending = realtek(&kernel).then_some(codec);
    lock(&EVENTS).frames_end = loaded.ending.is_some();

    let mut audio = AudioOpen {
        channels: channels.into(),
        bits: 16,
        no_delay_mode: NDL1_NO_DELAY_CUSTOM,
        no_delay_upper_ms: 48,
        no_delay_lower_ms: 16,
        channel: NDL1_CHANNEL_MAIN,
        source: NDL1_SOURCE_PCM,
        frequency: NDL1_48_KHZ,
    };
    // SAFETY: a complete struct NDL reads before returning.
    loaded.audio = unsafe { (libs.audio_open)(&mut audio) } == 0;
    if !loaded.audio {
        // A stream without sound beats no stream.
        // SAFETY: NDL's own C string, or null.
        let error = unsafe { (libs.ndl_error)() };
        let error = if error.is_null() {
            "unknown error".into()
        } else {
            // SAFETY: as above.
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        };
        logf!("audio: NDL could not open its output, the stream plays without sound: {error}");
    }
    *stream = Some(loaded);
    0
}

/// Ends a load and frees its pipeline.
fn close(libs: &Libs, stream: Stream) {
    logf!("starfish: closing, {} frames taken, {} refused", stream.fed, stream.refused);
    crate::log::flush();
    // From here the pipeline's thread no longer touches the ACB.
    lock(&EVENTS).acb = 0;
    let mut task: c_long = 0;
    // SAFETY: the load's own player and ACB, which nothing uses after this.
    unsafe {
        if stream.audio {
            (libs.audio_close)();
        }
        if stream.playing {
            if let Some(set) = libs.acb_set_low_delay {
                set(stream.acb, PANEL_NORMAL_DELAY.as_ptr(), &mut task);
            }
            (libs.push_eos)(stream.player);
        }
        (libs.unload)(stream.player);
        (libs.acb_set_state)(stream.acb, ACB_APP_FOREGROUND, ACB_PLAY_UNLOADED, &mut task);
        (libs.destroy)(stream.player);
        (libs.acb_destroy)(stream.acb);
        drop(Box::from_raw(stream.player));
    }
}

unsafe extern "C" fn unload() -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    match lock(&STREAM).take() {
        Some(stream) => {
            close(libs, stream);
            0
        }
        None => fail(c"not loaded"),
    }
}

unsafe extern "C" fn video_play(data: *mut c_void, len: u32, _pts: i64) -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    let mut stream = lock(&STREAM);
    let Some(stream) = stream.as_mut() else {
        return fail(c"not loaded");
    };
    let (data, len) = match stream.ending {
        Some(codec) => {
            // SAFETY: `Ndl::play_video_checked` passes a whole frame of `len` bytes.
            let frame = unsafe { std::slice::from_raw_parts(data.cast_const().cast::<u8>(), len as usize) };
            stream.frame.clear();
            stream.frame.extend_from_slice(codec.without_delimiter(frame));
            stream.frame.extend_from_slice(codec.frame_end());
            (stream.frame.as_ptr().cast::<c_void>(), stream.frame.len())
        }
        None => (data.cast_const(), len as usize),
    };
    let pts = stream.started.elapsed().as_nanos() as i64;
    lock(&EVENTS).times.push(pts);
    let payload = format!(
        "{{\"bufferAddr\":\"{data:p}\",\"bufferSize\":{len},\"pts\":{pts},\"esData\":{ES_VIDEO}}}\0"
    );
    let mut reply = CxxString { data: std::ptr::null_mut(), len: 0, local: [0; 2] };
    // SAFETY: `payload` ends in NUL, and the pipeline copies the frame before it returns. It
    // builds a `std::string` in `reply`, whose buffer is either its own `local` or on the heap.
    let (ok, full) = unsafe {
        (libs.feed)(&mut reply, stream.player, payload.as_ptr().cast());
        if reply.data.is_null() {
            (false, false)
        } else {
            let text = String::from_utf8_lossy(std::slice::from_raw_parts(reply.data, reply.len));
            let result = (text.contains("Ok"), text.contains("BufferFull"));
            if !std::ptr::eq(reply.data.cast_const().cast(), reply.local.as_ptr()) {
                (libs.cxx_delete)(reply.data.cast());
            }
            result
        }
    };
    if !ok {
        stream.refused += 1;
        lock(&EVENTS).times.0.pop_back();
        return fail(if full { c"the decoder's buffer is full" } else { c"the pipeline refused the frame" });
    }
    stream.fed += 1;
    if !stream.playing {
        stream.playing = true;
        logf!("starfish: first frame taken, {len} bytes");
        let mut task: c_long = 0;
        // SAFETY: the live ACB of this load.
        unsafe {
            (libs.acb_set_state)(stream.acb, ACB_APP_FOREGROUND, ACB_PLAY_PLAYING, &mut task);
            if let Some(set) = libs.acb_set_low_delay {
                let rc = set(stream.acb, PANEL_LOW_DELAY.as_ptr(), &mut task);
                logf!("starfish: panel low delay asked ({rc})");
            }
        }
    }
    0
}

unsafe extern "C" fn audio_play(data: *mut c_void, len: u32, _pts: i64) -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    // `Ndl`'s read lock keeps the output open for the call; a frame being fed does not hold it up.
    // SAFETY: NDL copies `len` bytes before it returns, and refuses them when no output is open.
    unsafe { (libs.audio_play)(data, len) }
}

fn hdr_payload(hdr: &HdrInfo) -> String {
    json!({
        "hdrType": "HDR10",
        "sei": {
            "displayPrimariesX0": hdr.display_primaries_x0,
            "displayPrimariesY0": hdr.display_primaries_y0,
            "displayPrimariesX1": hdr.display_primaries_x1,
            "displayPrimariesY1": hdr.display_primaries_y1,
            "displayPrimariesX2": hdr.display_primaries_x2,
            "displayPrimariesY2": hdr.display_primaries_y2,
            "whitePointX": hdr.white_point_x,
            "whitePointY": hdr.white_point_y,
            "minDisplayMasteringLuminance": hdr.min_display_mastering_luminance,
            "maxDisplayMasteringLuminance": hdr.max_display_mastering_luminance,
            "maxContentLightLevel": hdr.max_content_light_level,
            "maxPicAverageLightLevel": hdr.max_pic_average_light_level,
        },
        "vui": {
            "transferCharacteristics": hdr.transfer_characteristics,
            "colorPrimaries": hdr.color_primaries,
            "matrixCoeffs": hdr.matrix_coeffs,
            "videoFullRangeFlag": false,
        },
    })
    .to_string()
}

unsafe extern "C" fn set_hdr_info(hdr: HdrInfo) -> c_int {
    let Some(libs) = LIBS.get() else { return -1 };
    let stream = lock(&STREAM);
    let Some(stream) = stream.as_ref() else {
        return fail(c"not loaded");
    };
    // ACB gets the picture's type with the pipeline's video info, which follows the first frames.
    lock(&EVENTS).hdr = true;
    let Some(set) = libs.set_hdr_info else {
        // webOS 4.10 has no such call: the pipeline reads the metadata in the HEVC stream itself.
        return 0;
    };
    let Ok(payload) = CString::new(hdr_payload(&hdr)) else {
        return fail(c"invalid HDR metadata");
    };
    // SAFETY: the load's live player and a C string the pipeline parses before it returns.
    if unsafe { set(stream.player, payload.as_ptr()) } {
        0
    } else {
        fail(c"the pipeline refused the HDR metadata")
    }
}

unsafe extern "C" fn render_buffer_length(out: *mut c_int) -> c_int {
    let Some(get) = LIBS.get().and_then(|l| l.render_queue) else {
        return -1;
    };
    match lock(&STREAM).as_ref() {
        // SAFETY: the load's live player and `Ndl::render_buffer`'s writable int.
        Some(stream) if unsafe { get(stream.player, out) } => 0,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_realtek_chips_need_the_video_memory_device() {
        assert!(realtek("4.4.84-p.649.grampians.k5lp.1"));
        assert!(realtek("4.4.3-p.1.dreadlocks.k3lp.1"));
        assert!(!realtek("4.4.84-169.gld4tv.4"));
        assert!(!realtek(""));
    }

    #[test]
    fn the_decoder_delay_counts_only_times_inside_the_stream() {
        let mut d = Delay::default();
        d.add(100_000_000, 60_000_000);
        d.add(200_000_000, 180_000_000);
        d.add(200_000_000, 0);
        d.add(200_000_000, 300_000_000);
        assert_eq!((d.reports, d.min_ms, d.max_ms), (2, 20.0, 40.0));
        assert_eq!(d.average_ms(), 30.0);
    }

    #[test]
    fn load_payload_names_the_app_codec_and_size() {
        let payload: Value =
            serde_json::from_str(&load_payload("com.butterpollo.nightjar", "H265", 3840, 2160, "BUFFERSTREAM")).unwrap();
        let option = &payload["args"][0]["option"];
        assert_eq!(option["appId"], "com.butterpollo.nightjar");
        assert_eq!(option["externalStreamingInfo"]["contents"]["codec"], json!({ "video": "H265" }));
        assert_eq!(option["adaptiveStreaming"]["maxWidth"], 3840);
        assert_eq!(option["transmission"]["contentsType"], "WEBRTC");
        assert_eq!(payload["args"][0]["mediaTransportType"], "BUFFERSTREAM");
    }

    #[test]
    fn only_realtek_h264_takes_the_airplay_transport() {
        let k5lp = "4.4.3-p.1.k5lp.3";
        assert_eq!(transports(k5lp, Codec::H264), ["AIRPLAY-ES-PLAYER", "BUFFERSTREAM"]);
        assert_eq!(transports(k5lp, Codec::H265), ["BUFFERSTREAM"]);
        assert_eq!(transports("4.4.84-169.gld4tv.4", Codec::H264), ["BUFFERSTREAM"]);
    }

    #[test]
    fn a_frame_loses_only_a_delimiter_of_its_own_in_front() {
        let slice = [0, 0, 0, 1, 0x02, 0x01, 0xd0, 0, 0, 1, 0x46, 0x01];
        let led = |aud: &[u8]| [aud, &slice[..]].concat();
        let h265 = Codec::H265;
        assert_eq!(h265.without_delimiter(&slice), slice);
        assert_eq!(h265.without_delimiter(&led(&[0, 0, 0, 1, 0x46, 0x01, 0x50])), slice);
        assert_eq!(h265.without_delimiter(&led(&[0, 0, 1, 0x46, 0x01, 0x50])), slice);
        // A next start code of three bytes, as H.264 encoders write them.
        let h264 = [0, 0, 0, 1, 0x09, 0xf0, 0, 0, 1, 0x65, 0x88];
        assert_eq!(Codec::H264.without_delimiter(&h264), &h264[6..]);
        for odd in [&[][..], &[0, 0, 0, 1], &[1, 0x46, 0, 0, 1], &[0, 0, 0, 1, 0x46, 0x01, 0x50]] {
            assert_eq!(h265.without_delimiter(odd), odd);
        }
    }

    #[test]
    fn a_frame_end_closes_with_the_codecs_own_delimiter() {
        for codec in [Codec::H264, Codec::H265] {
            let end = codec.frame_end();
            let last = end.windows(4).rposition(|w| w == [0, 0, 0, 1]).unwrap();
            assert!(codec.is_delimiter(end[last + 4]));
        }
        // HEVC's end of sequence is NAL unit type 36.
        assert_eq!((Codec::H265.frame_end()[4] >> 1) & 0x3f, 36);
    }

    #[test]
    fn a_report_named_by_the_frame_before_counts_from_its_own_frame() {
        let mut fed = Fed::default();
        assert_eq!(fed.after(5), None);
        for pts in [10, 20, 30] {
            fed.push(pts);
        }
        assert_eq!((fed.after(10), fed.after(25), fed.after(30), fed.after(5)), (Some(20), Some(30), None, None));
        (0..100).for_each(|n| fed.push(100 + n));
        assert_eq!(fed.0.len(), Fed::KEPT);
        assert_eq!(fed.after(20), None);
    }

    #[test]
    fn video_data_marks_hdr_only_when_the_stream_is_hdr() {
        let info = r#"{"video":{"width":3840}}"#;
        assert_eq!(video_data(info, false).unwrap(), info);
        let hdr: Value = serde_json::from_str(&video_data(info, true).unwrap()).unwrap();
        assert_eq!(hdr["video"]["hdrType"], "HDR10");
        // The pipeline's own answer wins.
        let own = r#"{"video":{"hdrType":"HLG"}}"#;
        assert_eq!(video_data(own, true).unwrap(), own);
        assert_eq!(video_data("not json", true), None);
    }

    #[test]
    fn hdr_payload_keeps_the_primaries_order() {
        let hdr = HdrInfo {
            display_primaries_x0: 13250,
            display_primaries_x2: 34000,
            transfer_characteristics: 16,
            ..Default::default()
        };
        let payload: Value = serde_json::from_str(&hdr_payload(&hdr)).unwrap();
        assert_eq!(payload["sei"]["displayPrimariesX0"], 13250);
        assert_eq!(payload["sei"]["displayPrimariesX2"], 34000);
        assert_eq!(payload["vui"]["transferCharacteristics"], 16);
    }
}
