//! Native V4L2 M2M pipeline driver (only when native decoders are enabled — the
//! `native_decoders` setting, with `NIGHTJAR_NATIVE_DECODER` overriding; Linux): the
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
//! a capture-format change (coded size moving in the driver's opened-key check, or
//! `SourceChanged` from the module's capture-format re-read at dequeue) on a
//! keyframe access unit drops the session and parser state, rebuilds fresh, and
//! retries that access unit exactly once — leased pictures from the old session
//! stay valid (the lease holds its own dup'd fds and the shared inner), so nothing
//! on screen is disturbed. On a non-keyframe, or when the retry fails, the change
//! is refused visibly to FFmpeg as before. EOS is stream end: the session is
//! dropped, never drained.
//!
//! The rung opens only when the presenter can import the session's pictures: on the
//! OpenGL/EGL renderer the DMA-BUF importer takes the lease's exported fds as an NV12
//! descriptor (`upload_v4l2`), which is what `Decoder::dmabuf` reports. 10-bit (P010:
//! `R16`/`GR32` layers) is refused at the rung — `dmabuf::check_nv12_layers` takes
//! only `R8`/`GR88` today, so admitting it needs that check (and the import texture)
//! widened, noted in the module report. No fence is waited on here: the module's
//! dequeue returns a buffer only after poll signalled the driver finished it, which
//! is the completion sync a VA-API picture needs `vaSyncSurface` for on that path.

use std::sync::atomic::Ordering;
use std::sync::Arc;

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

/// Maximum time without any decoded output while frames are being submitted before
/// declaring the native session stalled and falling back to FFmpeg (the VT/Vulkan bound).
#[allow(dead_code)]
const SILENT_STALL_US: u64 = 1_500_000;

/// The `color_trc` a V4L2 picture's meta carries for its parsed VUI transfer
/// (mirroring the D3D12 rung): the signalled value — 18 for HLG (ARIB STD-B67),
/// so the presenter's HLG route (`hdr && color_trc == TRC_HLG`) fires — or 0
/// (unspecified) when the bitstream describes no colour.
#[allow(dead_code)]
pub(super) fn meta_color_trc(transfer: Option<u32>) -> i32 {
    transfer.map_or(0, |t| t as i32)
}

/// Remaining `poll(2)` timeout (ms) while draining the capture queue after queueing an access
/// unit: matches FFmpeg's `async_wait_us` bounded wait (`half a frame`, capped at 8 ms) until
/// this submit's own picture arrives (`got_own`), then drops to `0` ms for non-blocking drain.
#[allow(dead_code)]
pub(super) fn drain_poll_timeout_ms(
    wait_for_own: bool,
    got_own: bool,
    fps_millihz: u32,
    elapsed_us: u64,
) -> i32 {
    if !wait_for_own || got_own {
        return 0;
    }
    let budget_us = super::ffmpeg::async_wait_us(fps_millihz);
    let remaining_us = budget_us.saturating_sub(elapsed_us);
    if remaining_us == 0 {
        0
    } else {
        remaining_us.div_ceil(1_000).min(i32::MAX as u64) as i32
    }
}

/// Whether dropping an access unit after `PipelineFull` requires requesting an IDR frame
/// (the dropped AU may be a reference frame) versus proceeding normally when a retry succeeded.
#[allow(dead_code)]
pub(super) fn pipeline_full_status(queued_on_retry: bool) -> DecodeStatus {
    if queued_on_retry {
        DecodeStatus::Ok
    } else {
        DecodeStatus::NeedIdr
    }
}

/// Arms the silent-stall clock unless it is already armed: the first submit that
/// cannot produce output starts the 1.5 s bound, later ones do not restart it (the
/// `vk_direct` semantics). Pure so the arming rule tests on any host.
#[allow(dead_code)]
pub(super) fn arm_stall(since: Option<u64>, started_us: u64) -> Option<u64> {
    since.or(Some(started_us))
}

/// Whether a V4L2 session failure is the capture format moving under the open
/// session (`SourceChanged`: the `VIDIOC_G_FMT` re-read at dequeue no longer
/// matches the format latched at open — resolution or bit depth changed in the
/// driver). No other variant may rebuild: `BadParams` here names the parameters
/// a session refuses at open/queue (empty AU, unsupported shape), which a fresh
/// session refuses again. The driver's own coded-size check is the second
/// parameter-change signal and needs no classifier (it compares whole values).
#[allow(dead_code)]
pub(super) fn rebuild_kind(
    error: &crate::native_decode::v4l2_decode::V4l2DecodeError,
) -> super::RebuildKind {
    match error {
        crate::native_decode::v4l2_decode::V4l2DecodeError::SourceChanged => {
            super::RebuildKind::ParameterChange
        }
        _ => super::RebuildKind::Other,
    }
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

/// The native rung's pure gate: native decoders on (the shared resolver's verdict:
/// the `native_decoders` setting, overridden by `NIGHTJAR_NATIVE_DECODER`),
/// H.264 or HEVC (the V4L2 session opens no other codec — AV1 stays refused visibly),
/// 8-bit (the EGL importer takes NV12 layers only, see the header), not 4:4:4,
/// unpacked, not refused this stream, a presenter that can import the session's
/// pictures, a probed V4L2 decoder node offering the codec, and no specific hardware
/// decoder requested (`Hardware::Auto`): an explicit VAAPI/Software (or any other
/// single-backend) choice is the user's selection and this rung must never override
/// it, mirroring the Vulkan rung's `Auto` requirement in `setup_with_notice`.
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn rung_eligible(
    native_on: bool,
    codec: Codec,
    ten_bit: bool,
    chroma444: bool,
    chroma_packing: u8,
    refused: bool,
    presenter_ready: bool,
    device_found: bool,
    auto_hardware: bool,
) -> bool {
    native_on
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
/// `v4l2_decode::probe_all` over `/dev/video*`): the rung preempts FFmpeg's order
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
/// description is present: the rung's only colour-transfer source (the
/// negotiated `VideoSetup` carries none), carried into each picture's meta at
/// drain time (`meta_color_trc`).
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

/// Whether this access unit may open a fresh session: the parsed picture is an
/// IDR, or the host signalled the frame as IDR (`FrameType::Idr` is the only
/// keyframe marker the host carries). A fresh session needs exactly what a
/// keyframe carries — the new parameter sets and no reference to older pictures.
#[cfg(target_os = "linux")]
fn parsed_is_keyframe(parsed: &Parsed, frame_type: FrameType) -> bool {
    frame_type == FrameType::Idr
        || match parsed {
            Parsed::H264(info) => info.is_idr,
            Parsed::Hevc(info) => info.is_idr,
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
    /// In-rung session rebuilds this stream (capture-format change on a
    /// keyframe): counted for the log line, deliberately uncapped — see
    /// `pipeline::rebuild_decision`.
    rebuilds: u64,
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
            rebuilds: 0,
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
    /// Drops the session, the attribution FIFO and the active codec's parser
    /// state for an in-rung rebuild: the retry of the same (keyframe) access
    /// unit re-seeds the parser and opens a fresh session at the new size.
    /// Pictures already leased to the presenter keep their old session's inner
    /// alive (the lease holds dup'd fds), so dropping the session here cannot
    /// disturb what is on screen. The decoded-count sync re-bases to the
    /// shared counter and the stall clock restarts with the new session; the
    /// shared counters keep running, and no refused state is touched — the
    /// stream was never refused.
    fn reset_for_rebuild(&mut self) {
        self.session = None;
        self.opened_key = None;
        self.pending.clear();
        match self.codec {
            Codec::H264 => self.parser = SendParser(Parser::new()),
            Codec::Hevc => self.hevc_parser = SendHevcParser(HevcParser::new()),
            Codec::Av1 => {}
        }
        self.last_decoded_count = self.shared.counters.decoded.load(Ordering::Relaxed);
        self.stall_since_us = None;
        self.said_full = false;
        self.rebuilds = self.rebuilds.saturating_add(1);
        super::bump_decoder_generation();
    }

    fn push_pending_from_frame(&mut self, parsed: &Parsed, frame: &Frame, started: u64) {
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
    }

    /// Drains ready capture pictures (polling up to `async_wait_us` when `wait_for_own` is
    /// true until `target_number` arrives). Returns `(decoded_any, rebuild_after_drain)`.
    fn drain_pictures(
        &mut self,
        target_number: u32,
        is_keyframe: bool,
        rebuilt: bool,
        wait_for_own: bool,
    ) -> Result<(bool, bool), String> {
        use crate::media::{Picture, V4l2Meta};
        use nightjar_core::sdp::COLOR_RANGE_FULL;

        let fps_millihz = self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
        let drain_started = std::time::Instant::now();
        let mut decoded_any = false;
        let mut got_own = false;
        let mut rebuild_after_drain = false;

        loop {
            let elapsed_us = drain_started
                .elapsed()
                .as_micros()
                .min(u128::from(u64::MAX)) as u64;
            let timeout_ms = drain_poll_timeout_ms(wait_for_own, got_own, fps_millihz, elapsed_us);
            let next = self
                .session
                .as_ref()
                .expect("opened above")
                .wait_next_picture(timeout_ms);
            let decoded = match next {
                Ok(Some(decoded)) => decoded,
                Ok(None) => break,
                Err(error) => {
                    if !rebuilt && super::rebuild_decision(rebuild_kind(&error), is_keyframe) {
                        eprintln!(
                            "nightjar: native V4L2 capture format changed mid-stream ({error}) on a keyframe; rebuilding the session and retrying this access unit once"
                        );
                        rebuild_after_drain = true;
                        break;
                    }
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
            if (target_number.wrapping_sub(pending.number) as i32) <= 0 {
                got_own = true;
            }
            let ready = session::now_us();
            let counters = &self.shared.counters;
            counters.decoded.fetch_add(1, Ordering::Relaxed);
            counters
                .decode_us_total
                .fetch_add(ready.saturating_sub(pending.input_us), Ordering::Relaxed);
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
                // The AU's parsed VUI transfer (18 for HLG), so the presenter's
                // HLG route can fire; undescribed reads as 0.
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
        Ok((decoded_any, rebuild_after_drain))
    }

    fn submit_frame_linux(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        use crate::native_decode::v4l2_decode::{Session, SessionParams, V4l2DecodeError};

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
        // Parse -> open/flush -> queue -> drain, retried exactly once after an
        // in-rung rebuild (`rebuilt`): a capture-format change on a keyframe
        // (the coded-size check below, or `SourceChanged` at dequeue) drops the
        // session and parser state and re-runs this body on the same access
        // unit, whose parameter sets re-seed the fresh parser and open the
        // fresh session. Every other outcome leaves this loop exactly as before.
        let mut rebuilt = false;
        // Pictures drained before a mid-drain rebuild still count for the
        // stall arm after the loop (they were produced).
        let mut decoded_any = false;
        'attempt: loop {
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
                    if self.session.is_none() && !rebuilt && frame.frame_type != FrameType::Idr {
                        // No session yet and this is not the key frame that would open one.
                        // (`!rebuilt`: a fresh parser that cannot re-parse the retry AU
                        // has spent the one rebuild — that is the sticky fallback below,
                        // not another pictureless wait for a keyframe.)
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
            // HLG (transfer 18) is accepted here: the parsed transfer rides each
            // picture's meta at drain time via `meta_color_trc`, where the
            // presenter's HLG route (`hdr && color_trc == TRC_HLG`) draws it.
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
                    // In-rung rebuild, once: a coded-size change on a keyframe AU
                    // carries the new parameter sets, so a fresh session at the new
                    // size can decode this same AU (the AU has not been queued yet).
                    // A non-keyframe keeps the refusal below exactly as before: it
                    // references old-size pictures a new capture queue cannot serve.
                    if !rebuilt
                        && super::rebuild_decision(
                            super::RebuildKind::ParameterChange,
                            parsed_is_keyframe(&parsed, frame.frame_type),
                        )
                    {
                        eprintln!(
                            "nightjar: native V4L2 coded size changed mid-stream ({}x{} to {}x{}) on a keyframe; rebuilding the session and retrying this access unit once",
                            opened.size.0, opened.size.1, size.0, size.1
                        );
                        self.reset_for_rebuild();
                        rebuilt = true;
                        continue 'attempt;
                    }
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

            let is_keyframe = parsed_is_keyframe(&parsed, frame.frame_type);
            let queue_result = self
                .session
                .as_ref()
                .expect("opened above")
                .queue_picture(frame.data(), frame.enqueue_time_us as i64);
            let queued = match queue_result {
                Ok(()) => {
                    self.push_pending_from_frame(&parsed, frame, started);
                    true
                }
                Err(V4l2DecodeError::PipelineFull) => {
                    // Reclaim a queued picture from the presenter backlog and drain any
                    // finished capture pictures before retrying queue_picture once.
                    let _ = self.shared.evict_oldest();
                    let (drained, rebuild_now) =
                        self.drain_pictures(frame.number, is_keyframe, rebuilt, false)?;
                    decoded_any |= drained;
                    if rebuild_now {
                        self.reset_for_rebuild();
                        rebuilt = true;
                        continue 'attempt;
                    }
                    let retry = self
                        .session
                        .as_ref()
                        .expect("opened above")
                        .queue_picture(frame.data(), frame.enqueue_time_us as i64);
                    match retry {
                        Ok(()) => {
                            self.push_pending_from_frame(&parsed, frame, started);
                            true
                        }
                        Err(V4l2DecodeError::PipelineFull) => {
                            self.shared
                                .counters
                                .replaced
                                .fetch_add(1, Ordering::Relaxed);
                            self.stall_since_us = arm_stall(self.stall_since_us, started);
                            if !self.said_full {
                                self.said_full = true;
                                eprintln!(
                                    "nightjar: native V4L2: every driver buffer is still queued or shown, dropping this frame (counted, not repeated)"
                                );
                            }
                            return Ok(pipeline_full_status(false));
                        }
                        Err(error) => {
                            self.shared
                                .counters
                                .decode_errors
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(format!("native V4L2 queue failed: {error}"));
                        }
                    }
                }
                Err(error) => {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(format!("native V4L2 queue failed: {error}"));
                }
            };

            let (drained, rebuild_after_drain) =
                self.drain_pictures(frame.number, is_keyframe, rebuilt, queued)?;
            decoded_any |= drained;
            if rebuild_after_drain {
                self.reset_for_rebuild();
                rebuilt = true;
                continue 'attempt;
            }
            break;
        }
        // The driver finished nothing this submit (reorder delay): keep the 1.5 s stall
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
    fn rung_gate_needs_every_condition() {
        // (native_on, codec, ten_bit, chroma444, packing, refused, presenter_ready, device_found, auto_hardware)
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
            "native decoders off"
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
    fn meta_color_trc_carries_the_parsed_transfer_including_hlg() {
        // HLG is accepted on this rung and carried as 18 so the presenter's
        // HLG route (`hdr && color_trc == TRC_HLG`) fires; PQ/SDR keep their
        // values and no colour description reads as unspecified, as before.
        assert_eq!(
            meta_color_trc(Some(18)),
            18,
            "ARIB STD-B67 (HLG) transfer 18 is carried into the meta, not refused"
        );
        assert_eq!(meta_color_trc(Some(16)), 16, "PQ transfer 16 is not HLG");
        assert_eq!(meta_color_trc(Some(1)), 1, "BT.709 transfer 1 is not HLG");
        assert_eq!(
            meta_color_trc(None),
            0,
            "no colour description reads as unspecified, as before"
        );
        assert_eq!(
            meta_color_trc(Some(0)),
            0,
            "signalled unspecified reads as 0"
        );
    }

    #[test]
    fn source_changed_is_the_only_rebuildable_v4l2_failure() {
        // `SourceChanged` (the driver's capture-format re-read moved after
        // open) is the parameter-change class; every other variant — the
        // BadParams shapes a session refuses at open/queue, full, timeout,
        // io — stays Other, so none of them can trigger a rebuild. The
        // driver's own coded-size check is the second signal and is compared
        // whole in `submit_frame_linux`, no classifier needed.
        use super::super::RebuildKind;
        use crate::native_decode::v4l2_decode::V4l2DecodeError;
        assert_eq!(
            rebuild_kind(&V4l2DecodeError::SourceChanged),
            RebuildKind::ParameterChange
        );
        for error in [
            V4l2DecodeError::BadParams("empty access unit"),
            V4l2DecodeError::BadParams("only 4:2:0 H.264 opens a V4L2 session"),
            V4l2DecodeError::BadParams("coded size is zero"),
            V4l2DecodeError::PipelineFull,
            V4l2DecodeError::Timeout,
            V4l2DecodeError::Overflow,
            V4l2DecodeError::AuTooLarge {
                needed: 33,
                capacity: 32,
            },
            V4l2DecodeError::Io(5, "poll capture queue"),
            V4l2DecodeError::Unsupported("no node".to_owned()),
        ] {
            assert_eq!(
                rebuild_kind(&error),
                RebuildKind::Other,
                "non-identity failure: {error:?}"
            );
        }
        // And the shared decision composes: identity change + keyframe only.
        assert!(super::super::rebuild_decision(
            rebuild_kind(&V4l2DecodeError::SourceChanged),
            true
        ));
        assert!(!super::super::rebuild_decision(
            rebuild_kind(&V4l2DecodeError::SourceChanged),
            false
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parsed_keyframe_detection_reads_each_codec_shape() {
        // Linux-only: `Parsed` exists only there. First AU of each bundled
        // clip is the IDR carrying the parameter sets; the host's own IDR
        // marking also counts on its own. (FrameType is in scope via the
        // module's Linux import.)
        let h264 = crate::mp4::read(crate::latency_bench::H264_CLIP)
            .expect("bundled H.264 clip")
            .samples;
        let mut parser = Parser::new();
        let idr = parser
            .parse_access_unit(Codec::H264, &h264[0])
            .expect("first H.264 AU parses");
        assert!(idr.is_idr, "the clip opens on an IDR");
        let parsed = Parsed::H264(Box::new(idr));
        assert!(
            parsed_is_keyframe(&parsed, FrameType::P),
            "parsed IDR counts"
        );
        assert!(
            parsed_is_keyframe(&parsed, FrameType::Idr),
            "host IDR marking counts too"
        );

        let hevc = crate::mp4::read(crate::latency_bench::HEVC_CLIP)
            .expect("bundled HEVC clip")
            .samples;
        let mut hevc_parser = HevcParser::new();
        let idr = hevc_parser
            .parse_access_unit(&hevc[0])
            .expect("first HEVC AU parses");
        assert!(
            parsed_is_keyframe(&Parsed::Hevc(Box::new(idr)), FrameType::P),
            "the HEVC clip opens on an IDR"
        );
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

    #[test]
    fn drain_poll_timeout_bounds_wait_by_frame_budget_and_drops_once_own_arrives() {
        assert_eq!(drain_poll_timeout_ms(true, false, 60_000, 0), 8);
        assert_eq!(drain_poll_timeout_ms(true, false, 120_000, 0), 5);
        assert_eq!(drain_poll_timeout_ms(true, false, 120_000, 4_166), 0);
        assert_eq!(drain_poll_timeout_ms(true, true, 60_000, 0), 0);
        assert_eq!(drain_poll_timeout_ms(false, false, 60_000, 0), 0);
        assert_eq!(pipeline_full_status(true), DecodeStatus::Ok);
        assert_eq!(pipeline_full_status(false), DecodeStatus::NeedIdr);
    }
}
