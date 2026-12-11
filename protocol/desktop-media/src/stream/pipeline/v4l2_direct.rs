//! Native V4L2 M2M pipeline driver (`NIGHTJAR_NATIVE_DECODER=1` only, Linux): the
//! synchronous counterpart of `vk_direct`/`d3d12_direct` — access units go through
//! Phase 1's parser into the Phase 4 `v4l2_decode` session, and each decoded picture is
//! queued as [`Picture::V4l2Video`] with its output lease. The session opens lazily on
//! the first parseable access unit (the SPS/PPS it needs live there, as the other
//! drivers' do), and every failure — parse, open, queue, dequeue, parameter or
//! capture-format change, stall — is an `Err` the caller turns into the sticky FFmpeg
//! fallback, never a silent decoder switch.
//!
//! Stateful semantics this driver relies on (the module header of `v4l2_decode` states
//! them in full): queueing is asynchronous. An access unit goes onto the OUTPUT queue
//! and pictures come back in display order whenever the driver has finished them —
//! the driver reorders internally, so each picture is attributed here to the oldest
//! queued access unit (FIFO), and the presenter queue is never reordered beyond
//! `Shared`'s drop-oldest. A lease keeps its capture buffer out of the driver until
//! the picture goes. A same-format parameter change flushes the session
//! (`Session::flush`: STREAMOFF/STREAMON + accounting reset, dropping the FIFO);
//! a capture-format change (coded size or bit depth moving, `SourceChanged` from the
//! module) is refused visibly to FFmpeg instead of being rebuilt under leased
//! pictures. EOS is stream end: the session is dropped, never drained.
//!
//! The rung opens only when the presenter can import the session's pictures: on the
//! OpenGL/EGL renderer the DMA-BUF importer takes the lease's exported fds as an NV12
//! descriptor (`upload_v4l2`), which is what `Decoder::dmabuf` reports. 10-bit (P010:
//! `R16`/`GR32` layers) is refused at the rung — `dmabuf::check_nv12_layers` takes
//! only `R8`/`GR88` today, so admitting it needs that check (and the import texture)
//! widened, noted in the module report. No fence is waited on here: the module's
//! dequeue returns a buffer only after poll signalled the driver finished it, which
//! is the completion sync a VA-API picture needs `vaSyncSurface` for on that path.

use std::ffi::OsStr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

#[cfg(target_os = "linux")]
use nightjar_core::session;
use nightjar_core::session::{DecodeStatus, VideoSetup};
use nightjar_core::video::Frame;
#[cfg(target_os = "linux")]
use nightjar_core::video::FrameType;

#[cfg(target_os = "linux")]
use super::Decoded;
use super::Shared;
#[cfg(target_os = "linux")]
use super::lock;
use crate::native_decode::{Codec, HevcParser, Parser};

/// The environment switch for the native rung: exact value `"1"` only (the same switch
/// as `vk_direct`'s).
#[allow(dead_code)]
pub(super) const ENVIRONMENT: &str = "NIGHTJAR_NATIVE_DECODER";

/// Maximum time without any decoded output while frames are being submitted before
/// declaring the native session stalled and falling back to FFmpeg (the VT/Vulkan bound).
#[allow(dead_code)]
const SILENT_STALL_US: u64 = 1_500_000;

/// H.273 `transfer_characteristics` value for HLG (ARIB STD-B67; FFmpeg's
/// `AVCOL_TRC_ARIB_STD_B67`): the DMA-BUF import path cannot draw an HLG picture
/// (it has no plane-shader HLG route), so the rung refuses it visibly instead of
/// presenting it through the import.
#[allow(dead_code)]
const HLG_TRANSFER_CHARACTERISTICS: u32 = 18;

/// Whether a parsed stream's VUI/sequence transfer characteristics are HLG. `None`
/// (no colour description signalled) is not HLG.
#[allow(dead_code)]
pub(super) fn is_hlg_transfer(transfer: Option<u32>) -> bool {
    transfer == Some(HLG_TRANSFER_CHARACTERISTICS)
}

/// The `color_trc` a V4L2 picture's meta carries for its parsed VUI transfer
/// (mirroring the D3D12 rung): the signalled value, or 0 (unspecified) when the
/// bitstream describes no colour. Carrying the real value keeps the presenter's
/// HLG backstop (`hdr && color_trc == TRC_HLG`) reachable; the per-AU HLG refusal
/// in `submit_frame_linux` is unchanged and fires first.
#[allow(dead_code)]
pub(super) fn meta_color_trc(transfer: Option<u32>) -> i32 {
    transfer.map_or(0, |t| t as i32)
}

/// Arms the silent-stall clock unless it is already armed: the first submit that
/// cannot produce output starts the 1.5 s bound, later ones do not restart it (the
/// `vk_direct` semantics). Pure so the arming rule tests on any host.
#[allow(dead_code)]
pub(super) fn arm_stall(since: Option<u64>, started_us: u64) -> Option<u64> {
    since.or(Some(started_us))
}

/// Whether `value` switches the native rung on: exactly `"1"`.
pub(super) fn env_enabled(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

/// Runs `read` at most once across calls sharing `cell` and returns the cached
/// value thereafter: the pure core of [`env_on`]'s caching, testable with a
/// counting source.
#[allow(dead_code)]
fn env_on_cached(cell: &OnceLock<bool>, read: impl FnOnce() -> bool) -> bool {
    *cell.get_or_init(read)
}

/// Whether the environment switches the native rung on, read once and cached
/// (the `vt_direct_enabled` pattern): the switch is a process-lifetime opt-in,
/// and re-reading it per call only costs an environment lookup.
#[allow(dead_code)]
pub(super) fn env_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    env_on_cached(&ENABLED, || {
        env_enabled(std::env::var_os(ENVIRONMENT).as_deref())
    })
}

/// Whether the presenter can import native V4L2 pictures: `upload_v4l2` in the
/// presenter hands the lease's descriptor to the EGL DMA-BUF importer on Linux. That
/// branch exists only there, so — mirroring `vk_direct::presenter_wired` — the rung is
/// wired exactly where the presenting entry is (the call site additionally requires
/// this pipeline's `dmabuf` flag: the OpenGL renderer that imports).
#[allow(dead_code)]
pub(super) fn presenter_wired() -> bool {
    cfg!(target_os = "linux")
}

/// The native rung's pure gate: env on (the shared `NIGHTJAR_NATIVE_DECODER` switch),
/// H.264 or HEVC (the V4L2 session opens no other codec — AV1 stays refused visibly),
/// 8-bit (the EGL importer takes NV12 layers only, see the header), not 4:4:4,
/// unpacked, not refused this stream, a presenter that can import the session's
/// pictures, a probed V4L2 decoder node offering the codec, and no specific hardware
/// decoder requested (`Hardware::Auto`): an explicit VAAPI/Software (or any other
/// single-backend) choice is the user's selection and this rung must never override
/// it, mirroring the Vulkan rung's `Auto` requirement in `setup_with_notice`.
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn rung_eligible(
    env_on: bool,
    codec: Codec,
    ten_bit: bool,
    chroma444: bool,
    chroma_packing: u8,
    refused: bool,
    presenter_ready: bool,
    device_found: bool,
    auto_hardware: bool,
) -> bool {
    env_on
        && matches!(codec, Codec::H264 | Codec::Hevc)
        && !ten_bit
        && !chroma444
        && chroma_packing == 0
        && !refused
        && presenter_ready
        && device_found
        && auto_hardware
}

/// The decoder name the rung announces.
#[allow(dead_code)]
pub(super) fn decoder_name(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "h264 v4l2 (direct)",
        Codec::Hevc => "hevc v4l2 (direct)",
        Codec::Av1 => "av1 v4l2 (direct)",
    }
}

/// Whether a V4L2 M2M decoder node offering `codec` -> NV12 exists (the rung's probe,
/// `v4l2_decode::probe_all` over `/dev/video0..16`): the rung preempts FFmpeg's order
/// only when this finds a device. Linux-only ioctls; false everywhere else.
#[cfg(target_os = "linux")]
pub(super) fn probe_found(codec: Codec) -> bool {
    use crate::native_decode::v4l2_decode::{PIX_FMT_NV12, probe_all};
    !probe_all(codec, PIX_FMT_NV12).is_empty()
}

/// Non-Linux: no V4L2 node can be probed (see [`probe_found`]).
#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
pub(super) fn probe_found(_codec: Codec) -> bool {
    false
}

/// The stream's codec as the native parsers see it (the FFmpeg ladder's `codec_of`).
fn native_codec_of(setup: &VideoSetup) -> Codec {
    match super::ffmpeg::codec_of(setup) {
        crate::media::Codec::H264 => Codec::H264,
        crate::media::Codec::Hevc => Codec::Hevc,
        crate::media::Codec::Av1 => Codec::Av1,
    }
}

/// The Phase 1 parser behind a sole-owner move: its cros-codecs SPS/PPS cache is `Rc`,
/// so the parser itself is not `Send`, but it is only ever touched through `&mut` by
/// the one decoder thread that owns it — moving the whole value transfers that sole
/// ownership (as in `vk_direct`).
#[allow(dead_code)]
struct SendParser(Parser);

// SAFETY: see the type doc; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendParser {}

/// The HEVC parser behind the same sole-owner move.
#[allow(dead_code)]
struct SendHevcParser(HevcParser);

// SAFETY: see `SendParser`; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendHevcParser {}

/// One parsed access unit, codec-shaped as its parser produced it. Both payloads are
/// boxed: the parser info structs are far larger than a pointer, and inline variants
/// would inflate every `Parsed` (and every `Pending` carrying one) to the largest.
#[cfg(target_os = "linux")]
#[derive(Clone)]
enum Parsed {
    H264(Box<crate::native_decode::PictureInfo>),
    Hevc(Box<crate::native_decode::HevcPictureInfo>),
}

/// The parsed access unit's signalled transfer characteristics, when its colour
/// description is present: the rung's only HLG/colour-transfer source (the
/// negotiated `VideoSetup` carries none), used for the per-AU HLG refusal and
/// carried into each picture's meta at drain time.
#[cfg(target_os = "linux")]
fn parsed_transfer_characteristics(parsed: &Parsed) -> Option<u32> {
    match parsed {
        Parsed::H264(info) => info
            .params
            .h264
            .as_ref()
            .and_then(|h264| h264.vui.as_ref())
            .and_then(|vui| {
                vui.colour_description_present_flag
                    .then_some(u32::from(vui.transfer_characteristics))
            }),
        Parsed::Hevc(info) => info.params.vui.as_ref().and_then(|vui| {
            vui.colour_description_present_flag
                .then_some(vui.transfer_characteristics)
        }),
    }
}

/// An access unit queued on the OUTPUT queue and not yet matched by a dequeued
/// picture: the FIFO a display-order picture is attributed to (the driver reorders).
#[cfg(target_os = "linux")]
struct Pending {
    parsed: Parsed,
    number: u32,
    rtp: u32,
    receive_us: u64,
    enqueue_us: u64,
    input_us: u64,
    host_latency: u16,
    capture_start_host_us: u64,
}

/// The (coded size, profile/level controls) a session was opened or last flushed for;
/// compared whole per access unit against the session's opened key.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct OpenedKey {
    size: (u32, u32),
    profile_control: Option<i32>,
    level_control: Option<i32>,
}

/// Live native V4L2 decoder state owned by [`super::Decoder`]. The first access unit
/// that parses opens the session; until then non-IDR pictures are dropped asking for
/// a key frame, as the other drivers' session-less states do.
#[allow(dead_code)]
pub(super) struct V4l2Direct {
    setup: VideoSetup,
    shared: Arc<Shared>,
    codec: Codec,
    parser: SendParser,
    hevc_parser: SendHevcParser,
    #[cfg(target_os = "linux")]
    session: Option<crate::native_decode::v4l2_decode::Session>,
    /// The (coded size, profile/level controls) the session was opened or last
    /// flushed for: a size change mid-stream refuses visibly, a same-size parameter
    /// change flushes.
    #[cfg(target_os = "linux")]
    opened_key: Option<OpenedKey>,
    #[cfg(target_os = "linux")]
    pending: std::collections::VecDeque<Pending>,
    last_decoded_count: u64,
    stall_since_us: Option<u64>,
    said_full: bool,
}

#[allow(dead_code)]
impl V4l2Direct {
    pub(super) fn new(setup: VideoSetup, shared: Arc<Shared>) -> Self {
        let last_decoded_count = shared.counters.decoded.load(Ordering::Relaxed);
        let codec = native_codec_of(&setup);
        Self {
            setup,
            shared,
            codec,
            parser: SendParser(Parser::new()),
            hevc_parser: SendHevcParser(HevcParser::new()),
            #[cfg(target_os = "linux")]
            session: None,
            #[cfg(target_os = "linux")]
            opened_key: None,
            #[cfg(target_os = "linux")]
            pending: std::collections::VecDeque::new(),
            last_decoded_count,
            stall_since_us: None,
            said_full: false,
        }
    }

    /// Submits one access unit. `Err(reason)` means the native path cannot run for
    /// this stream and the caller falls back to FFmpeg stickily; output buffers fully
    /// leased (`PipelineFull` on queue) drop this access unit counted, and pictures
    /// the driver has not finished yet simply wait (the next submits drain them).
    pub(super) fn submit_frame(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = frame;
            Err("the native V4L2 decoder is Linux-only".to_owned())
        }
        #[cfg(target_os = "linux")]
        self.submit_frame_linux(frame)
    }
}

#[cfg(target_os = "linux")]
impl V4l2Direct {
    fn submit_frame_linux(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        use crate::media::{Picture, V4l2Meta};
        use crate::native_decode::v4l2_decode::{Session, SessionParams, V4l2DecodeError};
        use nightjar_core::sdp::COLOR_RANGE_FULL;

        let now_us = session::now_us();
        let decoded_now = self.shared.counters.decoded.load(Ordering::Relaxed);
        if decoded_now != self.last_decoded_count {
            self.last_decoded_count = decoded_now;
            self.stall_since_us = None;
        }
        if let Some(since) = self.stall_since_us
            && now_us.saturating_sub(since) >= SILENT_STALL_US
        {
            return Err("native V4L2 video produced no decoded frames within 1.5 s".into());
        }

        let started = session::now_us();
        let parsed_result: Result<Parsed, crate::native_decode::ParseError> = match self.codec {
            Codec::H264 => self
                .parser
                .0
                .parse_access_unit(Codec::H264, frame.data())
                .map(|info| Parsed::H264(Box::new(info))),
            Codec::Hevc => self
                .hevc_parser
                .0
                .parse_access_unit(frame.data())
                .map(|info| Parsed::Hevc(Box::new(info))),
            Codec::Av1 => {
                return Err(
                    "native V4L2 decoder requested but AV1 is not supported (H.264/HEVC only); falling back to FFmpeg"
                        .into(),
                );
            }
        };
        let parsed = match parsed_result {
            Ok(parsed) => parsed,
            Err(error) => {
                if self.session.is_none() && frame.frame_type != FrameType::Idr {
                    // No session yet and this is not the key frame that would open one.
                    if self.stall_since_us.is_none() {
                        self.stall_since_us = Some(started);
                    }
                    return Ok(DecodeStatus::NeedIdr);
                }
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                return Err(format!(
                    "native V4L2 {} could not parse the access unit: {error}",
                    match self.codec {
                        Codec::Hevc => "HEVC",
                        _ => "H.264",
                    }
                ));
            }
        };
        // HLG is refused here, before any session opens: the DMA-BUF presenter import
        // has no HLG route. The negotiated `VideoSetup` carries no transfer
        // characteristic, so the AU's parser VUI is the source. Refusal is the sticky
        // FFmpeg fallback. (The parsed transfer also rides each picture's meta at
        // drain time via `meta_color_trc`, keeping the presenter's HLG backstop
        // reachable; this refusal stays first.)
        let transfer_characteristics = parsed_transfer_characteristics(&parsed);
        if is_hlg_transfer(transfer_characteristics) {
            self.shared
                .counters
                .decode_errors
                .fetch_add(1, Ordering::Relaxed);
            return Err(
                "native V4L2 cannot present HLG (transfer_characteristics 18, ARIB STD-B67): \
                 the DMA-BUF import has no HLG route; falling back to FFmpeg"
                    .to_owned(),
            );
        }
        // 8-bit 4:2:0 only: the rung admits nothing else (the EGL importer takes NV12
        // layers), so a stream outside that shape parsed here refuses visibly and is
        // never copied through another path.
        let eight_bit_420 = match &parsed {
            Parsed::H264(info) => {
                info.params.chroma_format_idc == 1
                    && matches!(
                        (info.params.bit_depth_luma, info.params.bit_depth_chroma),
                        (8, 8)
                    )
            }
            Parsed::Hevc(info) => {
                info.params.chroma_format_idc == 1
                    && !info.params.separate_colour_plane_flag
                    && matches!(
                        (
                            info.params.bit_depth_luma_minus8,
                            info.params.bit_depth_chroma_minus8
                        ),
                        (0, 0)
                    )
            }
        };
        if !eight_bit_420 {
            self.shared
                .counters
                .decode_errors
                .fetch_add(1, Ordering::Relaxed);
            return Err(
                "native V4L2 only decodes 8-bit 4:2:0 H.264/HEVC (10-bit and 4:4:4 are refused here, not copied)"
                    .to_owned(),
            );
        }
        let params = match &parsed {
            Parsed::H264(info) => SessionParams::h264(&info.params),
            Parsed::Hevc(info) => SessionParams::hevc(&info.params),
        }
        .map_err(|error| format!("native V4L2 session parameters refused: {error}"))?;
        let key = OpenedKey {
            size: (params.coded_width, params.coded_height),
            profile_control: params.profile_control,
            level_control: params.level_control,
        };

        if self.session.is_none() {
            let session = Session::open_first(params)
                .map_err(|error| format!("native V4L2 session refused: {error}"))?;
            eprintln!(
                "nightjar: video decoder {} ({})",
                decoder_name(self.codec),
                session.path()
            );
            if self.stall_since_us.is_none() {
                self.stall_since_us = Some(started);
            }
            self.opened_key = Some(key);
            self.session = Some(session);
        } else if self.opened_key != Some(key) {
            let size = key.size;
            let opened = self.opened_key.expect("session open sets the key");
            if opened.size != size {
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                return Err(format!(
                    "native V4L2 coded size changed mid-stream ({}x{} to {}x{}); refusing instead of rebuilding the capture queue, falling back to FFmpeg",
                    opened.size.0, opened.size.1, size.0, size.1
                ));
            }
            // Same capture format, new parameters (profile/level): flush the stateful
            // session and drop the attribution FIFO with its stale pictures.
            if let Some(session) = self.session.as_ref() {
                session.flush().map_err(|error| {
                    format!("native V4l2 flush on parameter change failed: {error}")
                })?;
            }
            self.pending.clear();
            self.opened_key = Some(key);
            eprintln!(
                "nightjar: native V4L2 parameters changed at {size:?}; flushed decoder queues"
            );
        }

        let session = self.session.as_ref().expect("opened above");
        let queued = match session.queue_picture(frame.data(), frame.enqueue_time_us as i64) {
            Ok(()) => {
                self.pending.push_back(Pending {
                    parsed: parsed.clone(),
                    number: frame.number,
                    rtp: frame.rtp_timestamp,
                    receive_us: frame.receive_time_us,
                    enqueue_us: frame.enqueue_time_us,
                    input_us: started,
                    host_latency: frame.host_processing_latency,
                    capture_start_host_us: frame.capture_start_host_us,
                });
                true
            }
            Err(V4l2DecodeError::PipelineFull) => {
                // Every output buffer is still in the driver (or every capture buffer
                // is leased): drop this AU counted, the next one retries. The AU never
                // entered the session; if later frames reference it the driver says so
                // (a flagged capture buffer or a stall) and the rung falls back.
                self.shared
                    .counters
                    .replaced
                    .fetch_add(1, Ordering::Relaxed);
                // No output buffer is free, so this submit may produce nothing: arm the
                // stall bound (1.5 s, vk_direct semantics) unless it already runs. The
                // drain below may still recover a picture and clear it again.
                self.stall_since_us = arm_stall(self.stall_since_us, started);
                if !self.said_full {
                    self.said_full = true;
                    eprintln!(
                        "nightjar: native V4L2: every driver buffer is still queued or shown, dropping this frame (counted, not repeated)"
                    );
                }
                false
            }
            Err(error) => {
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                return Err(format!("native V4L2 queue failed: {error}"));
            }
        };
        let _ = queued;

        // Drain every picture the driver has finished (display order, FIFO attribution).
        let mut decoded_any = false;
        loop {
            let decoded = match session.try_next_picture() {
                Ok(Some(decoded)) => decoded,
                Ok(None) => break,
                Err(error) => {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(format!("native V4L2 dequeue failed: {error}"));
                }
            };
            let Some(pending) = self.pending.pop_front() else {
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                drop(decoded);
                return Err(
                    "native V4L2 produced a picture with no queued access unit to attribute it to"
                        .into(),
                );
            };
            let ready = session::now_us();
            let counters = &self.shared.counters;
            counters.decoded.fetch_add(1, Ordering::Relaxed);
            counters
                .decode_us_total
                .fetch_add(ready.saturating_sub(pending.input_us), Ordering::Relaxed);
            let fps_millihz = self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
            let mut timing = lock(&self.shared.decode_window);
            if timing.samples == 0 {
                timing.first_us = ready;
            }
            timing.last_us = ready;
            timing.samples += 1;
            timing.queue_us += pending.input_us.saturating_sub(pending.enqueue_us);
            let budget_us = 2_000_000_000 / u64::from(fps_millihz);
            timing.late += u32::from(ready.saturating_sub(pending.enqueue_us) >= budget_us);
            drop(timing);
            self.stall_since_us = None;
            decoded_any = true;

            let (p_display_w, p_display_h, p_coded_w, p_coded_h, sei, transfer) =
                match &pending.parsed {
                    Parsed::H264(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        &info.sei,
                        parsed_transfer_characteristics(&pending.parsed),
                    ),
                    Parsed::Hevc(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        &info.sei,
                        parsed_transfer_characteristics(&pending.parsed),
                    ),
                };
            let setup = self.setup;
            let pts = (i64::from(pending.number) << 32) | i64::from(pending.rtp);
            let (width, height) = (
                i32::try_from(p_display_w).unwrap_or(setup.width),
                i32::try_from(p_display_h).unwrap_or(setup.height),
            );
            let (lease_w, lease_h) = decoded.lease.coded_size();
            let (coded_width, coded_height) = (
                i32::try_from(lease_w)
                    .unwrap_or_else(|_| i32::try_from(p_coded_w).unwrap_or(width)),
                i32::try_from(lease_h)
                    .unwrap_or_else(|_| i32::try_from(p_coded_h).unwrap_or(height)),
            );
            let visible = (width < coded_width || height < coded_height)
                .then_some((width.max(0), height.max(0)));
            let meta = V4l2Meta {
                width,
                height,
                coded_width,
                coded_height,
                ten_bit: decoded.lease.capture_fourcc()
                    == crate::native_decode::v4l2_decode::PIX_FMT_P010,
                pts,
                color_space: match setup.color_space {
                    nightjar_core::sdp::COLORSPACE_REC_601 => 5,
                    nightjar_core::sdp::COLORSPACE_REC_2020 => 9,
                    _ => 1,
                },
                color_range: if setup.color_range == COLOR_RANGE_FULL {
                    2
                } else {
                    1
                },
                // The AU's parsed VUI transfer (HLG already refused at submit), so
                // the presenter's HLG backstop can fire; undescribed reads as 0.
                color_trc: meta_color_trc(transfer),
                centred_chroma: false,
                hdr10_plus_peak: sei.hdr10_plus_peak,
                dolby_vision: sei.dolby_vision,
                session_generation: decoded.lease.generation(),
            };
            self.shared.queue(Decoded {
                picture: Picture::V4l2Video {
                    lease: decoded.lease,
                    meta,
                },
                setup,
                rtp: pending.rtp,
                number: pending.number,
                receive_us: pending.receive_us,
                enqueue_us: pending.enqueue_us,
                input_us: pending.input_us,
                ready_us: ready,
                host_latency: pending.host_latency,
                capture_start_host_us: pending.capture_start_host_us,
                early: 0,
                first_block_us: 0,
                visible,
            });
        }
        // The driver finished nothing this submit (reorder delay, or every buffer
        // leased/in-driver from the PipelineFull arm above): keep the 1.5 s stall
        // bound running from the first such submit instead of leaving it disarmed
        // after an earlier picture cleared it.
        if !decoded_any {
            self.stall_since_us = arm_stall(self.stall_since_us, started);
        }
        Ok(DecodeStatus::Ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_switch_is_exactly_one() {
        assert!(env_enabled(Some(OsStr::new("1"))));
        for value in [
            None,
            Some(OsStr::new("")),
            Some(OsStr::new("0")),
            Some(OsStr::new("true")),
            Some(OsStr::new("01")),
            Some(OsStr::new("1 ")),
            Some(OsStr::new(" 1")),
        ] {
            assert!(!env_enabled(value), "{value:?} must not switch the rung on");
        }
    }

    #[test]
    fn env_read_is_cached_after_the_first_read() {
        use std::cell::Cell;
        let cell = OnceLock::new();
        let reads = Cell::new(0u32);
        assert!(
            env_on_cached(&cell, || {
                reads.set(reads.get() + 1);
                true
            }),
            "the first read's value is the cached one"
        );
        // A second read must neither run its source nor change the value: this
        // fails if the caching cell is ever bypassed (the old env_on() ==
        // env_on() assertion passed either way).
        assert!(
            env_on_cached(&cell, || {
                reads.set(reads.get() + 1);
                false
            }),
            "the cached value survives a later differing source"
        );
        assert_eq!(reads.get(), 1, "the environment source ran exactly once");
    }

    #[test]
    fn rung_gate_needs_every_condition() {
        // (env, codec, ten_bit, chroma444, packing, refused, presenter_ready, device_found, auto_hardware)
        let base = (
            true,
            Codec::H264,
            false,
            false,
            0u8,
            false,
            true,
            true,
            true,
        );
        let run = |gate: &dyn Fn(bool, Codec, bool, bool, u8, bool, bool, bool, bool) -> bool| {
            gate(
                base.0, base.1, base.2, base.3, base.4, base.5, base.6, base.7, base.8,
            )
        };
        assert!(run(&rung_eligible), "all conditions met opens the rung");
        assert!(
            rung_eligible(
                base.0,
                Codec::Hevc,
                base.2,
                base.3,
                base.4,
                base.5,
                base.6,
                base.7,
                base.8
            ),
            "HEVC 8-bit opens the rung like H.264"
        );
        assert!(
            !rung_eligible(
                false, base.1, base.2, base.3, base.4, base.5, base.6, base.7, base.8
            ),
            "env off"
        );
        assert!(
            !rung_eligible(
                base.0,
                Codec::Av1,
                base.2,
                base.3,
                base.4,
                base.5,
                base.6,
                base.7,
                base.8
            ),
            "AV1: the V4L2 session opens H.264/HEVC only"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, true, base.3, base.4, base.5, base.6, base.7, base.8
            ),
            "10-bit: the EGL importer takes NV12 layers only (P010 refused at the rung)"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, true, base.4, base.5, base.6, base.7, base.8
            ),
            "4:4:4"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, base.3, 1, base.5, base.6, base.7, base.8
            ),
            "packed"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, base.3, base.4, true, base.6, base.7, base.8
            ),
            "refused this stream"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, base.3, base.4, base.5, false, base.7, base.8
            ),
            "presenter cannot import yet"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, base.3, base.4, base.5, base.6, false, base.8
            ),
            "no probed V4L2 decoder node"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, base.2, base.3, base.4, base.5, base.6, base.7, false
            ),
            "a specific hardware decoder was requested: the rung must not override the user's selection"
        );
    }

    #[test]
    fn presenter_wiring_gates_the_rung_on_its_lease_contract() {
        // Pin the presenter entry itself (via the `VideoTexture` type path: the
        // `upload` module is private to `present`, the method is `pub(crate)`), so
        // deleting `upload_v4l2` fails to compile here; also pin the lease contract
        // the presenter consumes (capture fourcc + coded size), plus the wiring flag
        // actually gating the rung.
        #[cfg(target_os = "linux")]
        {
            let _upload_entry = crate::stream::present::VideoTexture::upload_v4l2;
            let _capture_fourcc = crate::native_decode::V4l2OutputLease::capture_fourcc;
            let _coded_size = crate::native_decode::V4l2OutputLease::coded_size;
            assert!(
                presenter_wired(),
                "the Linux presenter imports native V4L2 pictures (upload_v4l2)"
            );
        }
        #[cfg(not(target_os = "linux"))]
        assert!(
            !presenter_wired(),
            "no DMA-BUF import entry off Linux: the rung stays refused"
        );
        assert_eq!(
            rung_eligible(
                true,
                Codec::H264,
                false,
                false,
                0,
                false,
                presenter_wired(),
                true,
                true
            ),
            presenter_wired(),
            "with every other condition met the rung opens exactly where the presenter can import"
        );
    }

    #[test]
    fn stall_bound_is_the_shared_one_and_a_half_seconds() {
        assert_eq!(SILENT_STALL_US, 1_500_000);
    }

    #[test]
    fn meta_color_trc_carries_the_parsed_transfer() {
        assert_eq!(
            meta_color_trc(Some(18)),
            18,
            "HLG stays 18 so the presenter's HLG backstop (hdr && color_trc==TRC_HLG) can fire"
        );
        assert_eq!(meta_color_trc(Some(16)), 16, "PQ transfer 16");
        assert_eq!(meta_color_trc(Some(1)), 1, "BT.709 transfer 1");
        assert_eq!(
            meta_color_trc(None),
            0,
            "no colour description reads as unspecified, as before"
        );
    }

    #[test]
    fn hlg_transfer_characteristics_are_refused_by_name() {
        assert!(is_hlg_transfer(Some(18)), "ARIB STD-B67 (HLG) transfer 18");
        assert!(!is_hlg_transfer(Some(16)), "PQ transfer 16 is not HLG");
        assert!(!is_hlg_transfer(Some(0)), "unspecified is not HLG");
        assert!(!is_hlg_transfer(None), "no colour description is not HLG");
    }

    #[test]
    fn stall_arming_starts_once_and_never_restarts() {
        assert_eq!(
            arm_stall(None, 100),
            Some(100),
            "first no-output submit arms"
        );
        assert_eq!(
            arm_stall(Some(100), 200),
            Some(100),
            "a running stall keeps its start (the 1.5 s bound is not restarted)"
        );
        assert_eq!(
            arm_stall(None, 300),
            Some(300),
            "after output cleared it, the next no-output submit arms afresh"
        );
    }
}
