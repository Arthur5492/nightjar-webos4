//! Native VA-API pipeline driver (only when native decoders are enabled — the
//! `native_decoders` setting, with `NIGHTJAR_NATIVE_DECODER` overriding; Linux):
//! the synchronous counterpart of `v4l2_direct` — access units go through Phase 1's
//! parser into the `vaapi_decode` session, and each decoded picture is queued as
//! [`Picture::VaapiVideo`] with its surface lease. The session opens lazily on the
//! first parseable access unit (the SPS/PPS it needs live there, as the other
//! drivers' do), and every failure — parse, open, decode, parameter or size change,
//! stall — is an `Err` the caller turns into the sticky FFmpeg fallback, never a
//! silent decoder switch. No GPU execution is claimed: this rung has not decoded on
//! a real VA-API driver yet (the ignored gate in `vaapi_decode` is the NUC run).
//!
//! Differences from `v4l2_direct`, by the session's contract: decode is synchronous
//! (one access unit in, its picture out — there is no OUTPUT-queue FIFO to
//! attribute). Colour transfers propagate exactly as the other rungs carry them:
//! every parsed VUI transfer (HLG 18/ARIB STD-B67, PQ, SDR, unspecified) rides the
//! picture's meta through `meta_color_trc`, so an HLG picture reaches the
//! presenter's HLG route (`native_picture_route` -> `HlgImported`, as on
//! `v4l2_direct`) instead of being refused here. A same-size parameter change
//! flushes the session
//! (`Session::flush`: context destroyed/recreated); a coded-size change on a
//! keyframe access unit drops the session and parser state, rebuilds fresh, and
//! retries that access unit exactly once — leased surfaces from the old session
//! stay valid (the lease holds the session's inner), so nothing on screen is
//! disturbed. On a non-keyframe, or when the retry fails, the change is refused
//! visibly to FFmpeg.
//!
//! The rung opens only when the presenter can import the session's pictures: on
//! the OpenGL/EGL renderer the DMA-BUF importer takes the lease's exported
//! descriptor (`upload_vaapi`), which is what `Decoder::dmabuf` reports. 10-bit
//! (P010) is refused at the rung: the importer takes NV12 layers only, and the
//! session opens 8-bit streams only this wave.

use std::sync::Arc;
use std::sync::atomic::Ordering;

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

/// The `color_trc` a VA-API picture's meta carries for its parsed VUI transfer
/// (mirroring the V4L2 rung): the signalled value — 18 for HLG (ARIB STD-B67),
/// so the presenter's HLG route (`hdr && color_trc == TRC_HLG`) fires — or 0
/// (unspecified) when the bitstream describes no colour.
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

/// Whether the presenter can import native VA-API pictures: `upload_vaapi` in the
/// presenter hands the lease's descriptor to the EGL DMA-BUF importer on Linux
/// (mirroring `v4l2_direct::presenter_wired`); the call site additionally requires
/// this pipeline's `dmabuf` flag: the OpenGL renderer that imports.
#[allow(dead_code)]
pub(super) fn presenter_wired() -> bool {
    cfg!(target_os = "linux")
}

/// The native rung's pure gate: native decoders on (the shared resolver's verdict:
/// the `native_decoders` setting, overridden by `NIGHTJAR_NATIVE_DECODER`),
/// H.264 or HEVC (the VA-API session opens no other codec — AV1 stays refused
/// visibly this wave), 8-bit (the EGL importer takes NV12 layers only, see the
/// header), not 4:4:4, unpacked, not refused this stream, a presenter that can
/// import the session's pictures, a probed VA-API render node offering the
/// codec, and no specific hardware decoder requested (`Hardware::Auto`): an
/// explicit VAAPI/Software (or any other single-backend) choice is the user's
/// selection and this rung must never override it, mirroring the other rungs.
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
        Codec::H264 => "h264 vaapi (direct)",
        Codec::Hevc => "hevc vaapi (direct)",
        Codec::Av1 => "av1 vaapi (direct)",
    }
}

/// Whether a VA-API render node offers `codec` VLD decode (the rung's probe over
/// `/dev/dri/renderD*`, cached per codec process-wide): the rung preempts FFmpeg's
/// order only when this finds a device. Linux-only libva calls; false elsewhere.
#[cfg(target_os = "linux")]
pub(super) fn probe_found(codec: Codec) -> bool {
    crate::native_decode::vaapi_probe_found(codec)
}

/// Non-Linux: no VA-API node can be probed (see [`probe_found`]).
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
/// ownership (as in `v4l2_direct`).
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
/// would inflate every `Parsed` to the largest.
#[cfg(target_os = "linux")]
#[derive(Clone)]
enum Parsed {
    H264(Box<crate::native_decode::PictureInfo>),
    Hevc(Box<crate::native_decode::HevcPictureInfo>),
}

/// The parsed access unit's signalled transfer characteristics, when its colour
/// description is present: the rung's only colour-transfer source (the negotiated
/// `VideoSetup` carries none), carried into each picture's meta at queue time
/// (`meta_color_trc`) — HLG (18) included, so the presenter's HLG route fires.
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

/// The (coded size, VA profile, bit depth, chroma format) a session was opened for;
/// any change requires rebuilding `VaapiSession` because `VAConfig`/`VAProfile` and surface
/// RT formats are immutable after `vaCreateConfig`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OpenedKey {
    pub(super) size: (u32, u32),
    pub(super) profile: i32,
    pub(super) bit_depth: u8,
    pub(super) chroma_format_idc: u8,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KeyChangeAction {
    Keep,
    RebuildSession,
    Refuse,
}

/// Decides whether a mid-stream session parameter change reuses the open session, rebuilds a
/// fresh session on a keyframe (once per submit), or refuses to the FFmpeg fallback.
#[allow(dead_code)]
pub(super) fn classify_key_change(
    opened: OpenedKey,
    incoming: OpenedKey,
    is_keyframe: bool,
    already_rebuilt: bool,
) -> KeyChangeAction {
    if opened == incoming {
        return KeyChangeAction::Keep;
    }
    if !already_rebuilt && super::rebuild_decision(super::RebuildKind::ParameterChange, is_keyframe)
    {
        KeyChangeAction::RebuildSession
    } else {
        KeyChangeAction::Refuse
    }
}

/// Whether dropping an access unit after `PipelineFull` requires requesting an IDR frame.
#[allow(dead_code)]
pub(super) fn pipeline_full_status(decoded_on_retry: bool) -> DecodeStatus {
    if decoded_on_retry {
        DecodeStatus::Ok
    } else {
        DecodeStatus::NeedIdr
    }
}

/// Live native VA-API decoder state owned by [`super::Decoder`]. The first access
/// unit that parses opens the session; until then non-IDR pictures are dropped
/// asking for a key frame, as the other drivers' session-less states do.
#[allow(dead_code)]
pub(super) struct VaapiDirect {
    setup: VideoSetup,
    shared: Arc<Shared>,
    codec: Codec,
    parser: SendParser,
    hevc_parser: SendHevcParser,
    #[cfg(target_os = "linux")]
    session: Option<crate::native_decode::VaapiSession>,
    /// The (coded size, VA profile, bit depth, chroma) the session was opened for:
    /// any change mid-stream rebuilds once on a keyframe (else refuses visibly).
    #[cfg(target_os = "linux")]
    opened_key: Option<OpenedKey>,
    last_decoded_count: u64,
    stall_since_us: Option<u64>,
    said_full: bool,
    /// In-rung session rebuilds this stream (size/profile change on a keyframe):
    /// counted for the log line, deliberately uncapped — see
    /// `pipeline::rebuild_decision`.
    rebuilds: u64,
}

#[allow(dead_code)]
impl VaapiDirect {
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
            last_decoded_count,
            stall_since_us: None,
            said_full: false,
            rebuilds: 0,
        }
    }

    /// Submits one access unit. `Err(reason)` means the native path cannot run for
    /// this stream and the caller falls back to FFmpeg stickily; a pool with every
    /// surface leased (`PipelineFull` on decode) drops this access unit counted,
    /// and the stall bound (1.5 s) decides if that persists into a fallback.
    pub(super) fn submit_frame(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = frame;
            Err("the native VA-API decoder is Linux-only".to_owned())
        }
        #[cfg(target_os = "linux")]
        self.submit_frame_linux(frame)
    }
}

#[cfg(target_os = "linux")]
impl VaapiDirect {
    /// Drops the session and the active codec's parser state for an in-rung
    /// rebuild: the retry of the same (keyframe) access unit re-seeds the parser
    /// and opens a fresh session at the new size. Pictures already leased to the
    /// presenter keep their old session's inner alive (the lease holds it), so
    /// dropping the session here cannot disturb what is on screen. The
    /// decoded-count sync re-bases to the shared counter and the stall clock
    /// restarts with the new session; the shared counters keep running, and no
    /// refused state is touched — the stream was never refused.
    fn reset_for_rebuild(&mut self) {
        self.session = None;
        self.opened_key = None;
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

    fn submit_frame_linux(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        use crate::media::{Picture, V4l2Meta};
        use crate::native_decode::vaapi_decode::{VaSessionParams, VaapiDecodeError};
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
            return Err("native VA-API video produced no decoded frames within 1.5 s".into());
        }

        let started = session::now_us();
        // Parse -> open/flush -> decode, retried exactly once after an in-rung
        // rebuild (`rebuilt`): a coded-size change on a keyframe drops the session
        // and parser state and re-runs this body on the same access unit, whose
        // parameter sets re-seed the fresh parser and open the fresh session.
        let mut rebuilt = false;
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
                        "native VA-API decoder requested but AV1 is not supported (H.264/HEVC only); falling back to FFmpeg"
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
                        "native VA-API {} could not parse the access unit: {error}",
                        match self.codec {
                            Codec::Hevc => "HEVC",
                            _ => "H.264",
                        }
                    ));
                }
            };
            let transfer = parsed_transfer_characteristics(&parsed);
            // HLG (transfer 18) is accepted here, as on the V4L2 rung: the
            // parsed transfer rides each picture's meta at queue time via
            // `meta_color_trc`, where the presenter's HLG route
            // (`hdr && color_trc == TRC_HLG`) draws it.
            // 8-bit 4:2:0 only: the rung admits nothing else (the EGL importer takes
            // NV12 layers and the session opens 8-bit only), so a stream outside
            // that shape parsed here refuses visibly and is never copied through
            // another path.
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
                    "native VA-API only decodes 8-bit 4:2:0 H.264/HEVC (10-bit and 4:4:4 are refused here, not copied)"
                        .to_owned(),
                );
            }
            let params = match &parsed {
                Parsed::H264(info) => VaSessionParams::h264(&info.params),
                Parsed::Hevc(info) => VaSessionParams::hevc(&info.params),
            }
            .map_err(|error| format!("native VA-API session parameters refused: {error}"))?;
            let (bit_depth, chroma_format_idc) = match &parsed {
                Parsed::H264(info) => (info.params.bit_depth_luma, info.params.chroma_format_idc),
                Parsed::Hevc(info) => (
                    info.params.bit_depth_luma_minus8.saturating_add(8),
                    info.params.chroma_format_idc,
                ),
            };
            let key = OpenedKey {
                size: (params.coded_width, params.coded_height),
                profile: params.profile,
                bit_depth,
                chroma_format_idc,
            };

            if self.session.is_none() {
                let session = crate::native_decode::VaapiSession::open_first(params)
                    .map_err(|error| format!("native VA-API session refused: {error}"))?;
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
            } else if let Some(opened) = self.opened_key {
                match classify_key_change(
                    opened,
                    key,
                    parsed_is_keyframe(&parsed, frame.frame_type),
                    rebuilt,
                ) {
                    KeyChangeAction::Keep => {}
                    KeyChangeAction::RebuildSession => {
                        eprintln!(
                            "nightjar: native VA-API stream parameters changed mid-stream ({}x{} profile {} to {}x{} profile {}) on a keyframe; rebuilding the session and retrying this access unit once",
                            opened.size.0,
                            opened.size.1,
                            opened.profile,
                            key.size.0,
                            key.size.1,
                            key.profile,
                        );
                        self.reset_for_rebuild();
                        rebuilt = true;
                        continue 'attempt;
                    }
                    KeyChangeAction::Refuse => {
                        self.shared
                            .counters
                            .decode_errors
                            .fetch_add(1, Ordering::Relaxed);
                        return Err(format!(
                            "native VA-API stream parameters changed mid-stream ({}x{} profile {} to {}x{} profile {}); refusing instead of reusing incompatible VA config/surfaces, falling back to FFmpeg",
                            opened.size.0,
                            opened.size.1,
                            opened.profile,
                            key.size.0,
                            key.size.1,
                            key.profile,
                        ));
                    }
                }
            }

            let session = self.session.as_ref().expect("opened above");
            let decode_once = || match &parsed {
                Parsed::H264(info) => session.decode_h264(frame.data(), info),
                Parsed::Hevc(info) => session.decode_hevc(frame.data(), info),
            };
            let decoded = match decode_once() {
                Ok(decoded) => decoded,
                Err(VaapiDecodeError::PipelineFull) => {
                    let _ = self.shared.evict_oldest();
                    match decode_once() {
                        Ok(decoded) => decoded,
                        Err(VaapiDecodeError::PipelineFull) => {
                            self.shared
                                .counters
                                .replaced
                                .fetch_add(1, Ordering::Relaxed);
                            self.stall_since_us = arm_stall(self.stall_since_us, started);
                            if !self.said_full {
                                self.said_full = true;
                                eprintln!(
                                    "nightjar: native VA-API: every surface is leased or referenced, dropping this frame (counted, not repeated)"
                                );
                            }
                            return Ok(pipeline_full_status(false));
                        }
                        Err(error) => {
                            self.shared
                                .counters
                                .decode_errors
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(format!("native VA-API decode failed: {error}"));
                        }
                    }
                }
                Err(error) => {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(format!("native VA-API decode failed: {error}"));
                }
            };

            let ready = session::now_us();
            let counters = &self.shared.counters;
            counters.decoded.fetch_add(1, Ordering::Relaxed);
            counters
                .decode_us_total
                .fetch_add(ready.saturating_sub(started), Ordering::Relaxed);
            let fps_millihz = self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
            let mut timing = lock(&self.shared.decode_window);
            if timing.samples == 0 {
                timing.first_us = ready;
            }
            timing.last_us = ready;
            timing.samples += 1;
            timing.queue_us += started.saturating_sub(frame.enqueue_time_us);
            let budget_us = 2_000_000_000 / u64::from(fps_millihz);
            timing.late += u32::from(ready.saturating_sub(frame.enqueue_time_us) >= budget_us);
            drop(timing);
            self.stall_since_us = None;

            let (p_display_w, p_display_h, sei) = match &parsed {
                Parsed::H264(info) => (
                    info.params.display_width,
                    info.params.display_height,
                    &info.sei,
                ),
                Parsed::Hevc(info) => (
                    info.params.display_width,
                    info.params.display_height,
                    &info.sei,
                ),
            };
            let setup = self.setup;
            let pts = (i64::from(frame.number) << 32) | i64::from(frame.rtp_timestamp);
            let (width, height) = (
                i32::try_from(p_display_w).unwrap_or(setup.width),
                i32::try_from(p_display_h).unwrap_or(setup.height),
            );
            let (lease_w, lease_h) = decoded.lease.coded_size();
            let (coded_width, coded_height) = (
                i32::try_from(lease_w).unwrap_or(width),
                i32::try_from(lease_h).unwrap_or(height),
            );
            let visible = (width < coded_width || height < coded_height)
                .then_some((width.max(0), height.max(0)));
            let meta = V4l2Meta {
                width,
                height,
                coded_width,
                coded_height,
                ten_bit: false,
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
                picture: Picture::VaapiVideo {
                    lease: Box::new(decoded.lease),
                    meta,
                },
                setup,
                rtp: frame.rtp_timestamp,
                number: frame.number,
                receive_us: frame.receive_time_us,
                enqueue_us: frame.enqueue_time_us,
                input_us: started,
                ready_us: ready,
                host_latency: frame.host_processing_latency,
                capture_start_host_us: frame.capture_start_host_us,
                early: 0,
                first_block_us: 0,
                visible,
            });
            break;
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
            "AV1: the VA-API session opens H.264/HEVC only this wave"
        );
        assert!(
            !rung_eligible(
                base.0, base.1, true, base.3, base.4, base.5, base.6, base.7, base.8
            ),
            "10-bit: the EGL importer takes NV12 layers only (refused at the rung)"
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
            "no probed VA-API render node"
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
        // deleting `upload_vaapi` fails to compile here; also pin the lease
        // contract the presenter consumes (coded size + descriptor), plus the
        // wiring flag actually gating the rung.
        #[cfg(target_os = "linux")]
        {
            let _upload_entry = crate::stream::present::VideoTexture::upload_vaapi;
            let _descriptor = crate::native_decode::VaapiOutputLease::descriptor;
            let _coded_size = crate::native_decode::VaapiOutputLease::coded_size;
            let _generation = crate::native_decode::VaapiOutputLease::generation;
            assert!(
                presenter_wired(),
                "the Linux presenter imports native VA-API pictures (upload_vaapi)"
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
        assert_eq!(meta_color_trc(Some(16)), 16, "PQ transfer 16");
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
    fn same_size_profile_change_rebuilds_instead_of_flushing_stale_config() {
        let base = OpenedKey {
            size: (1920, 1080),
            profile: 7,
            bit_depth: 8,
            chroma_format_idc: 1,
        };
        assert_eq!(
            classify_key_change(base, base, false, false),
            KeyChangeAction::Keep
        );
        let new_profile = OpenedKey {
            profile: 18,
            ..base
        };
        assert_eq!(
            classify_key_change(base, new_profile, true, false),
            KeyChangeAction::RebuildSession,
            "same-size profile change on keyframe must recreate VAConfig via session rebuild"
        );
        assert_eq!(
            classify_key_change(base, new_profile, false, false),
            KeyChangeAction::Refuse,
            "non-keyframe profile change must refuse cleanly"
        );
        assert_eq!(
            classify_key_change(base, new_profile, true, true),
            KeyChangeAction::Refuse,
            "second mismatch after rebuild must refuse"
        );
        assert_eq!(pipeline_full_status(true), DecodeStatus::Ok);
        assert_eq!(pipeline_full_status(false), DecodeStatus::NeedIdr);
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
}
