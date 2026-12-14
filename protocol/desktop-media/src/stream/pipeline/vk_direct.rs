//! Native Vulkan Video (H.264/HEVC/AV1) pipeline driver (only when native decoders are
//! enabled — the `native_decoders` setting, with `NIGHTJAR_NATIVE_DECODER` overriding):
//! the counterpart of `macos_vt_direct` — access units go through Phase 1's
//! parser into the Phase 2 `vk_decode`/`vk_decode_hevc`/`vk_decode_av1` session (fully
//! async submits: `decode_picture` acknowledges, the lease's timeline value is
//! the presenter's wait), and each submitted picture is queued as
//! [`Picture::VkVideo`] with its output lease. The session opens lazily on the first
//! parseable access unit (the SPS/PPS it needs live there, as the VT session's do), and
//! every failure — parse, open, decode, stall — is an `Err` the caller turns into the
//! sticky FFmpeg fallback, never a silent decoder switch. The one failure that does
//! not fall back is a parameter-set change (an SPS/PPS/VPS fingerprint or AV1
//! sequence refusal) on a keyframe access unit: the session and parser state are
//! dropped and rebuilt fresh, and the same access unit is retried exactly once on
//! the new session (see `submit_frame`); a retry failure, or a parameter change on
//! a non-keyframe, keeps the sticky fallback.
//!
//! The rung opens only when the presenter can sample the session's images: the session
//! decodes on the SDL renderer's own Vulkan device (the GPU device the pipeline was
//! built with, `Session::open_on_device`), and the presenter samples its leased output
//! images in place on that device (`Planes::sample_vk_image`). That presenter path
//! exists on Linux (the GPU renderer with the patched SDL's shared Vulkan device);
//! elsewhere [`presenter_wired`] stays false, the rung refuses visibly at setup, and no
//! GPU decode runs.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use nightjar_core::sdp::COLOR_RANGE_FULL;
use nightjar_core::session::{self, DecodeStatus, VideoSetup};
use nightjar_core::video::{Frame, FrameType};
#[cfg(target_os = "linux")]
use sdl3_sys::everything::*;

use super::{Decoded, Shared, lock};
use crate::media::{Picture, VkMeta};
use crate::native_decode::vk_decode::{
    DecodedPicture, Session as H264Session, SharedDevice, VkDecodeError,
};
use crate::native_decode::vk_decode_av1::{Session as Av1Session, VkAv1DecodeError};
use crate::native_decode::vk_decode_hevc::{Session as HevcSession, VkHevcDecodeError};
use crate::native_decode::{Av1FrameType, Av1Parser, Codec, HevcParser, Parser};
#[cfg(target_os = "linux")]
use crate::stream::pyrowave_sdk::zero_copy::{self, SdlVulkan};

/// Maximum time without any decoded output while frames are being submitted before declaring
/// the native session stalled and falling back to FFmpeg (the VT direct bound).
const SILENT_STALL_US: u64 = 1_500_000;

/// Whether the presenter can sample native Vulkan pictures: the decode session opens on
/// the renderer's Vulkan device ([`Session::open_on_device`] on the pipeline's GPU
/// device) and the presenter samples its leased images in place on that device
/// (`Planes::sample_vk_image`). Both halves exist only on Linux — the sampling entry is
/// in the Linux-only presenter module, and the GPU renderer's shared Vulkan device is
/// the Linux Vulkan-video path — so the rung stays refused, visibly, everywhere else.
pub(super) fn presenter_wired() -> bool {
    cfg!(target_os = "linux")
}

/// The renderer's Vulkan device (`gpu`, the SDL GPU device the pipeline was built with)
/// as a [`SharedDevice`] for [`Session::open_on_device`]: refused, naming why, when the
/// renderer is not the GPU renderer, when its device was not made with the video
/// features or the video decode extensions, or when SDL does not share its device.
///
/// # Safety
/// `gpu` must be a live SDL GPU device that outlives the session made from it (the
/// renderer keeps its device alive while streams run on the decoder thread).
#[cfg(target_os = "linux")]
unsafe fn shared_device(gpu: *mut c_void, codec: Codec) -> Result<SharedDevice, String> {
    // SAFETY: Caller guarantees `gpu` is the renderer's live SDL GPU device.
    unsafe {
        let sdl = SdlVulkan::of_device(gpu.cast::<SDL_GPUDevice>())?;
        sdl.require(zero_copy::Features::video())?;
        // The extensions the device was actually made with (marked at renderer creation),
        // as `device_context` checks them for FFmpeg's Vulkan video: the three the
        // session submits with must be among them, or its entry points do not exist.
        let props = SDL_GetGPUDeviceProperties(gpu.cast::<SDL_GPUDevice>());
        let made_with = crate::vulkan_video::Extensions(SDL_GetNumberProperty(
            props,
            crate::vulkan_video::EXTENSIONS_PROPERTY.as_ptr(),
            0,
        ) as u32)
        .usable();
        let (codec_extension, codec_label): (&std::ffi::CStr, &str) = match codec {
            Codec::H264 => (c"VK_KHR_video_decode_h264", "VK_KHR_video_decode_h264"),
            Codec::Hevc => (c"VK_KHR_video_decode_h265", "VK_KHR_video_decode_h265"),
            Codec::Av1 => (c"VK_KHR_video_decode_av1", "VK_KHR_video_decode_av1"),
        };
        let needed = crate::vulkan_video::Extensions::among([
            c"VK_KHR_video_queue",
            c"VK_KHR_video_decode_queue",
            codec_extension,
        ]);
        if made_with.and(needed) != needed {
            return Err(format!(
                "the renderer's Vulkan device was created without the Vulkan video decode \
                 extensions (VK_KHR_video_queue, VK_KHR_video_decode_queue, {codec_label})"
            ));
        }
        let get_instance_proc_addr = zero_copy::get_instance_proc_addr()?;
        let instance = ash::Instance::load(
            &ash::StaticFn {
                get_instance_proc_addr,
            },
            sdl.instance,
        );
        let device = ash::Device::load(instance.fp_v1_0(), sdl.device);
        Ok(SharedDevice {
            instance,
            device,
            physical_device: sdl.physical_device,
            video_queue_family: None,
            copy_queue_family: None,
            queue_lock: sdl.lock.cast(),
            get_instance_proc_addr,
        })
    }
}

/// Non-Linux: no shared-device presenter exists (see [`presenter_wired`]), so the rung
/// refuses visibly instead of opening an owned-device session nobody can sample.
#[cfg(not(target_os = "linux"))]
unsafe fn shared_device(_gpu: *mut c_void, _codec: Codec) -> Result<SharedDevice, String> {
    Err("native Vulkan device sharing is Linux-only (presenter not wired here)".into())
}

/// The native rung's pure gate: native decoders on (the shared resolver's verdict:
/// the `native_decoders` setting, overridden by `NIGHTJAR_NATIVE_DECODER`), a capable
/// codec (H.264, HEVC or AV1,
/// at 8 or 10 bits — the presenter samples the two-plane image of the
/// session's chosen depth and chroma, `native_vk_sampleable`, and the
/// session's probe refuses visibly when the driver does not offer that
/// format, so depth alone no longer excludes a codec), unpacked, not refused
/// this stream, and a presenter that can sample the session's output.
/// 4:4:4 is eligible unpacked (`chroma_packing == 0`) for HEVC/AV1 only: the
/// Vulkan 4:4:4 formats are planar two-plane, while packed 4:4:4
/// (`chroma_packing != 0`, the D3D12VA AYUV/Y410 route) and H.264 4:4:4 stay
/// refused here. `ten_bit` stays a parameter (the call site's negotiated
/// depth) but no longer gates: both depths are eligible for every codec here.
#[allow(clippy::too_many_arguments)]
pub(super) fn rung_eligible(
    native_on: bool,
    codec: Codec,
    _ten_bit: bool,
    chroma444: bool,
    chroma_packing: u8,
    refused: bool,
    presenter_ready: bool,
) -> bool {
    native_on
        && matches!(codec, Codec::H264 | Codec::Hevc | Codec::Av1)
        && (!chroma444 || matches!(codec, Codec::Hevc | Codec::Av1))
        && chroma_packing == 0
        && !refused
        && presenter_ready
}

/// The stream's codec as the native parsers see it (the FFmpeg ladder's `codec_of`).
fn native_codec_of(setup: &VideoSetup) -> Codec {
    match super::ffmpeg::codec_of(setup) {
        crate::media::Codec::H264 => Codec::H264,
        crate::media::Codec::Hevc => Codec::Hevc,
        crate::media::Codec::Av1 => Codec::Av1,
    }
}

fn codec_label(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "H.264",
        Codec::Hevc => "HEVC",
        Codec::Av1 => "AV1",
    }
}

/// The Phase 1 parser behind a sole-owner move: its cros-codecs SPS/PPS cache is `Rc`, so
/// the parser itself is not `Send`, but it is only ever touched through `&mut` by the one
/// decoder thread that owns it — moving the whole value transfers that sole ownership.
struct SendParser(Parser);

// SAFETY: see the type doc; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendParser {}

/// The HEVC parser behind the same sole-owner move.
struct SendHevcParser(HevcParser);

// SAFETY: see `SendParser`; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendHevcParser {}

/// The AV1 parser behind the same sole-owner move.
struct SendAv1Parser(Av1Parser);

// SAFETY: see `SendParser`; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendAv1Parser {}

/// The open native session for the stream's codec: H.264 decodes through
/// `vk_decode`, HEVC through `vk_decode_hevc`, AV1 through `vk_decode_av1`;
/// all hand out the same lease/picture types. Every variant is boxed: the
/// session types are multi-kilobyte (`HevcSession` alone is 5 KiB+), a session
/// opens once per stream, and `Option<NativeSession>` in `VkDirect` should not
/// carry the largest codec's stack footprint for its whole lifetime.
enum NativeSession {
    H264(Box<H264Session>),
    Hevc(Box<HevcSession>),
    Av1(Box<Av1Session>),
}

impl NativeSession {
    /// Non-blocking GPU-confirmation poll (see each session's
    /// `confirmed_decoded`): how many decodes' fences have signalled. An
    /// error (device loss included) is the sticky-fallback FATAL path.
    fn poll_confirmed(&mut self) -> Result<u64, String> {
        match self {
            NativeSession::H264(session) => session
                .confirmed_decoded()
                .map_err(|error| format!("native Vulkan video decode failed: {error}")),
            NativeSession::Hevc(session) => session
                .confirmed_decoded()
                .map_err(|error| format!("native Vulkan HEVC decode failed: {error}")),
            NativeSession::Av1(session) => session
                .confirmed_decoded()
                .map_err(|error| format!("native Vulkan AV1 decode failed: {error}")),
        }
    }
}

/// Newly GPU-confirmed decodes since `applied` was last synced into the shared
/// counter: saturating, so a restarted session's smaller count applies nothing
/// rather than underflowing. Pure.
fn confirmed_delta(applied: u64, confirmed: u64) -> u64 {
    confirmed.saturating_sub(applied)
}

/// One parsed access unit, codec-shaped as its parser produced it. Variants are
/// boxed for the same reason as `NativeSession`'s: the info types are large
/// (`HevcPictureInfo` alone is 4.6 KiB) and only one codec is live per stream.
enum Parsed {
    H264(Box<crate::native_decode::PictureInfo>),
    Hevc(Box<crate::native_decode::HevcPictureInfo>),
    Av1(Box<crate::native_decode::Av1PictureInfo>),
}

/// Arms the stall clock at `started_us` when it is not already running: a submit that
/// produces no picture starts/continues the clock (never restarts it), and a successful
/// picture clears it in `submit_frame`.
fn arm_stall_since(stall_since_us: &mut Option<u64>, started_us: u64) {
    if stall_since_us.is_none() {
        *stall_since_us = Some(started_us);
    }
}

/// The parsed picture's signalled transfer characteristics, when its colour
/// description is present: H.264/HEVC from the SPS VUI, AV1 from the sequence
/// colour config. `VideoSetup` carries no transfer (only the negotiated format
/// mask, `color_space` = matrix, and `color_range`), so the bitstream is the
/// rung's only colour-transfer source — carried into each picture's `VkMeta`
/// (`meta_color_trc`), where the presenter routes transfer 18 (HLG) to its HLG
/// plane-shader draw.
fn parsed_transfer_characteristics(parsed: &Parsed) -> Option<u32> {
    match parsed {
        Parsed::H264(info) => info
            .params
            .h264
            .as_ref()
            .and_then(|h264| h264.vui.as_ref())
            .filter(|vui| vui.colour_description_present_flag)
            .map(|vui| u32::from(vui.transfer_characteristics)),
        Parsed::Hevc(info) => info
            .params
            .vui
            .as_ref()
            .filter(|vui| vui.colour_description_present_flag)
            .map(|vui| vui.transfer_characteristics),
        Parsed::Av1(info) => info
            .params
            .color_description_present_flag
            .then_some(u32::from(info.params.transfer_characteristics)),
    }
}

/// The `color_trc` a Vulkan picture's meta carries for its parsed transfer
/// (mirroring the D3D12/V4L2 rungs): the signalled value — 18 for HLG, so the
/// presenter's HLG route fires — or 0 (unspecified) when the bitstream
/// describes no colour. Every picture carries it, including a mid-stream
/// switch to transfer 18 after the session opened.
fn meta_color_trc(transfer: Option<u32>) -> i32 {
    transfer.map_or(0, |t| t as i32)
}

/// A decode attempt's failure, normalized across the codec sessions so the
/// submit tail (counted drop on a full ring, sticky fallback otherwise) is one path.
#[derive(Debug)]
enum DecodeFail {
    /// Every output image stayed leased: drop this AU (counted), request an IDR,
    /// and skip non-keyframes until one arrives.
    Full,
    /// The session refused because the parameter identity changed under it
    /// (see the `*_rebuild_kind` classifiers): on a keyframe the submit retries
    /// this AU once on a rebuilt session, otherwise it is the sticky fallback.
    ParameterChange(String),
    /// A reference/DPB refusal (`MissingReference`, `DpbExhausted`,
    /// `ReferenceEvicted`): fatal normally, but triggers one session rebuild
    /// when recovering from `awaiting_idr` on a keyframe.
    StaleDpb(String),
    Fatal(String),
}

fn hevc_shape_supported(params: &crate::native_decode::HevcParams) -> bool {
    matches!(params.chroma_format_idc, 1 | 3)
        && !params.separate_colour_plane_flag
        && matches!(
            (params.bit_depth_luma_minus8, params.bit_depth_chroma_minus8),
            (0, 0) | (2, 2)
        )
}

fn retry_while_full<T, FEvict, FRetry>(
    initial: Result<T, DecodeFail>,
    mut evict: FEvict,
    mut retry: FRetry,
) -> Result<T, DecodeFail>
where
    FEvict: FnMut() -> bool,
    FRetry: FnMut() -> Result<T, DecodeFail>,
{
    let mut result = initial;
    while matches!(result, Err(DecodeFail::Full)) && evict() {
        result = retry();
    }
    result
}

fn decode_vk_picture(
    session: &mut NativeSession,
    au: &[u8],
    parsed: &Parsed,
) -> Result<Option<DecodedPicture>, DecodeFail> {
    match (session, parsed) {
        (NativeSession::H264(session), Parsed::H264(info)) => session
            .decode_picture(au, info)
            .map_err(|error| match error {
                VkDecodeError::PipelineFull => DecodeFail::Full,
                error if h264_rebuild_kind(&error) == super::RebuildKind::ParameterChange => {
                    DecodeFail::ParameterChange(format!(
                        "native Vulkan video decode failed: {error}"
                    ))
                }
                error @ VkDecodeError::ReferenceEvicted => {
                    DecodeFail::StaleDpb(format!("native Vulkan video decode failed: {error}"))
                }
                other => DecodeFail::Fatal(format!("native Vulkan video decode failed: {other}")),
            })
            .map(Some),
        (NativeSession::Hevc(session), Parsed::Hevc(info)) => {
            hevc_attempt(session.decode_picture(au, info))
        }
        (NativeSession::Av1(session), Parsed::Av1(info)) => session
            .decode_picture(au, info)
            .map_err(|error| match error {
                VkAv1DecodeError::PipelineFull => DecodeFail::Full,
                error if av1_rebuild_kind(&error) == super::RebuildKind::ParameterChange => {
                    DecodeFail::ParameterChange(format!("native Vulkan AV1 decode failed: {error}"))
                }
                error @ (VkAv1DecodeError::MissingReference | VkAv1DecodeError::DpbExhausted) => {
                    DecodeFail::StaleDpb(format!("native Vulkan AV1 decode failed: {error}"))
                }
                other => DecodeFail::Fatal(format!("native Vulkan video decode failed: {other}")),
            })
            .map(Some),
        _ => Err(DecodeFail::Fatal(
            "native Vulkan parsed codec mismatch".to_owned(),
        )),
    }
}

/// Whether an H.264 session refusal is the parameter-set identity check in
/// `vk_decode::Session::decode_picture` (new SPS/PPS ids, or new contents under
/// the same ids): the session raises it as the typed
/// [`VkDecodeError::ParameterChange`], as opposed to any other `BadParams` it
/// raises on this picture's own derivations.
fn h264_rebuild_kind(error: &VkDecodeError) -> super::RebuildKind {
    match error {
        VkDecodeError::ParameterChange(_) => super::RebuildKind::ParameterChange,
        _ => super::RebuildKind::Other,
    }
}

/// Whether an HEVC session refusal is the fingerprint check in
/// `vk_decode_hevc::Session::decode_picture` (any VPS/PPS/SPS field the session
/// was built from differs): the session raises it as the typed
/// [`VkHevcDecodeError::ParameterChange`].
fn hevc_rebuild_kind(error: &VkHevcDecodeError) -> super::RebuildKind {
    match error {
        VkHevcDecodeError::ParameterChange(_) => super::RebuildKind::ParameterChange,
        _ => super::RebuildKind::Other,
    }
}

/// Whether an AV1 session refusal is the sequence-identity check in
/// `vk_decode_av1::Session::decode_picture` (`info.params != seq_params`):
/// the session raises it as the typed [`VkAv1DecodeError::ParameterChange`],
/// as opposed to the picture derivations AV1 refuses (`BadParams` on fields).
fn av1_rebuild_kind(error: &VkAv1DecodeError) -> super::RebuildKind {
    match error {
        VkAv1DecodeError::ParameterChange(_) => super::RebuildKind::ParameterChange,
        _ => super::RebuildKind::Other,
    }
}

/// Whether this access unit may open a fresh session: the parsed picture is a
/// keyframe for its codec (H.264/HEVC `is_idr`, AV1 `KeyFrame`), or the host
/// signalled the frame as IDR (`FrameType::Idr` is the only keyframe marker the
/// host carries for any codec). A fresh session needs exactly what a keyframe
/// carries — the new parameter sets and no reference to older pictures.
fn parsed_is_keyframe(parsed: &Parsed, frame_type: FrameType) -> bool {
    frame_type == FrameType::Idr
        || match parsed {
            Parsed::H264(info) => info.is_idr,
            Parsed::Hevc(info) => info.is_idr,
            Parsed::Av1(info) => info.frame.frame_type == Av1FrameType::KeyFrame,
        }
}

/// Whether a decoded picture is presented: AV1 hidden frames (`show_frame`
/// clear, not show-existing) decode as references but are never queued —
/// their show-existing presentation arrives as its own picture. Every other
/// codec's `Some` picture is shown, as is an AV1 coded `show_frame` frame or
/// a show-existing copy.
fn parsed_picture_is_shown(parsed: &Parsed) -> bool {
    match parsed {
        Parsed::Av1(info) => info.frame.show_existing_frame || info.frame.show_frame,
        _ => true,
    }
}

/// Maps an HEVC session result onto the shared submit tail: `Ok(None)` is a
/// decoded-but-not-for-output reference picture (counted decoded by the
/// caller, never queued), `PipelineFull` is the counted drop, a fingerprint
/// refusal is the parameter-change retry, anything else is the sticky
/// fallback. Pure over the payload type so the mapping is unit-testable
/// without a live session.
fn hevc_attempt<T>(result: Result<Option<T>, VkHevcDecodeError>) -> Result<Option<T>, DecodeFail> {
    match result {
        Ok(picture) => Ok(picture),
        Err(VkHevcDecodeError::PipelineFull) => Err(DecodeFail::Full),
        Err(error) if hevc_rebuild_kind(&error) == super::RebuildKind::ParameterChange => Err(
            DecodeFail::ParameterChange(format!("native Vulkan HEVC decode failed: {error}")),
        ),
        Err(error @ (VkHevcDecodeError::MissingReference(_) | VkHevcDecodeError::DpbExhausted)) => {
            Err(DecodeFail::StaleDpb(format!(
                "native Vulkan video decode failed: {error}"
            )))
        }
        Err(other) => Err(DecodeFail::Fatal(format!(
            "native Vulkan video decode failed: {other}"
        ))),
    }
}

/// Live native Vulkan Video decoder state owned by [`super::Decoder`]. The first access
/// unit that parses opens the session; until then non-IDR pictures are dropped asking for
/// a key frame, as the VT driver's session-less state does.
pub(super) struct VkDirect {
    setup: VideoSetup,
    shared: Arc<Shared>,
    /// The renderer's SDL GPU device to decode on (the pipeline's `Hardware` device),
    /// as a raw address so this state stays `Send` like the decoder it rides on; 0 when
    /// the renderer has none, which refuses the rung at the first frame.
    gpu: usize,
    codec: Codec,
    parser: SendParser,
    hevc_parser: SendHevcParser,
    av1_parser: SendAv1Parser,
    session: Option<NativeSession>,
    /// This session's confirmed-decode count already synced into
    /// `shared.counters.decoded` (stall accounting keys off GPU confirmation,
    /// never submit returns, under async submission).
    applied_confirmed: u64,
    stall_since_us: Option<u64>,
    said_full: bool,
    /// An unrecoverable `PipelineFull` dropped a frame, leaving the DPB behind
    /// the stream: non-keyframes are skipped requesting an IDR until a keyframe
    /// recovers cleanly without latching sticky FFmpeg fallback.
    awaiting_idr: bool,
    /// In-rung session rebuilds this stream (parameter change on a keyframe):
    /// counted for the log line, deliberately uncapped — see
    /// `pipeline::rebuild_decision`.
    rebuilds: u64,
}

impl VkDirect {
    pub(super) fn new(setup: VideoSetup, shared: Arc<Shared>, gpu: *mut c_void) -> Self {
        let codec = native_codec_of(&setup);
        Self {
            setup,
            shared,
            gpu: gpu as usize,
            codec,
            parser: SendParser(Parser::new()),
            hevc_parser: SendHevcParser(HevcParser::new()),
            av1_parser: SendAv1Parser(Av1Parser::new()),
            session: None,
            applied_confirmed: 0,
            stall_since_us: None,
            said_full: false,
            awaiting_idr: false,
            rebuilds: 0,
        }
    }

    /// Drops the session and the active codec's parser state for an in-rung
    /// rebuild: the next parse of the same (keyframe) access unit re-seeds the
    /// parser from the parameter sets it carries, and the session reopens
    /// lazily on that AU. The stall clock restarts with the new session (the
    /// session-open arm in `submit_frame`), the confirmed-count sync restarts
    /// at the new session's zero, and the shared counters keep running — the
    /// stream was never refused, so no `vk_refused` state is touched here.
    fn reset_for_rebuild(&mut self) {
        self.session = None;
        match self.codec {
            Codec::H264 => self.parser = SendParser(Parser::new()),
            Codec::Hevc => self.hevc_parser = SendHevcParser(HevcParser::new()),
            Codec::Av1 => self.av1_parser = SendAv1Parser(Av1Parser::new()),
        }
        self.applied_confirmed = 0;
        self.stall_since_us = None;
        self.said_full = false;
        self.awaiting_idr = false;
        self.rebuilds = self.rebuilds.saturating_add(1);
        super::bump_decoder_generation();
    }

    /// Submits one access unit. `Err(reason)` means the native path cannot run for this
    /// stream and the caller falls back to FFmpeg stickily; a picture whose output ring is
    /// fully leased is counted replaced and dropped (`Ok`), mirroring the queue it came from.
    pub(super) fn submit_frame(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        let now_us = session::now_us();
        // Stall accounting keys off GPU-confirmed decodes, never submit
        // returns: sync this session's confirmed count into the shared
        // `decoded` counter first (a confirmation clears the stall clock; a
        // submit that merely queued does not).
        if let Some(session) = self.session.as_mut() {
            let confirmed = match session.poll_confirmed() {
                Ok(confirmed) => confirmed,
                Err(message) => {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(message);
                }
            };
            let delta = confirmed_delta(self.applied_confirmed, confirmed);
            if delta > 0 {
                self.applied_confirmed = confirmed;
                self.shared
                    .counters
                    .decoded
                    .fetch_add(delta, Ordering::Relaxed);
                self.stall_since_us = None;
            }
        }
        if let Some(since) = self.stall_since_us
            && now_us.saturating_sub(since) >= SILENT_STALL_US
        {
            return Err("native Vulkan video produced no decoded frames within 1.5 s".into());
        }

        let started = session::now_us();
        // Parse -> open -> decode, retried exactly once after an in-rung rebuild
        // (`rebuilt`): a parameter-set change on a keyframe drops the session and
        // parser state and re-runs this body on the same access unit, whose
        // parameter sets re-seed the fresh parser and open the fresh session.
        // Every other outcome leaves this loop exactly as before.
        let mut rebuilt = false;
        // An AV1 access unit may carry several pictures (hidden reference
        // frames plus show-existing presentations, in decode order): AV1
        // parses to a picture list and every picture is decoded in turn
        // below, queueing only the shown ones. H.264/HEVC carry one picture
        // per access unit, as before.
        'attempt: loop {
            let parsed_result: Result<Vec<Parsed>, crate::native_decode::ParseError> =
                match self.codec {
                    Codec::H264 => self
                        .parser
                        .0
                        .parse_access_unit(Codec::H264, frame.data())
                        .map(|info| vec![Parsed::H264(Box::new(info))]),
                    Codec::Hevc => self
                        .hevc_parser
                        .0
                        .parse_access_unit(frame.data())
                        .map(|info| vec![Parsed::Hevc(Box::new(info))]),
                    Codec::Av1 => {
                        self.av1_parser
                            .0
                            .parse_access_unit_multi(frame.data())
                            .map(|infos| {
                                infos
                                    .into_iter()
                                    .map(|info| Parsed::Av1(Box::new(info)))
                                    .collect()
                            })
                    }
                };
            let pictures = match parsed_result {
                Ok(pictures) => pictures,
                Err(error) => {
                    if (self.session.is_none() || self.awaiting_idr)
                        && !rebuilt
                        && frame.frame_type != FrameType::Idr
                    {
                        // Waiting for a keyframe (no session yet, or recovering from a
                        // PipelineFull drop) and this is not an IDR. (`!rebuilt`: a
                        // fresh parser that cannot re-parse the retry AU has spent the
                        // one rebuild — that is the sticky fallback below.)
                        arm_stall_since(&mut self.stall_since_us, started);
                        return Ok(DecodeStatus::NeedIdr);
                    }
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(format!(
                        "native Vulkan {} could not parse the access unit: {error}",
                        codec_label(self.codec)
                    ));
                }
            };
            let au_is_keyframe = pictures
                .iter()
                .any(|parsed| parsed_is_keyframe(parsed, frame.frame_type));
            if self.awaiting_idr && !au_is_keyframe {
                arm_stall_since(&mut self.stall_since_us, started);
                return Ok(DecodeStatus::NeedIdr);
            }
            // 8- or 10-bit 4:2:0 (all codecs) or 4:4:4 (HEVC `chroma_format_idc`
            // 3, AV1 profile 1 with no subsampling) at one depth: the presenter
            // samples the two-plane image of the picture's depth and chroma
            // (`Planes::sample_vk_image` validates format against the planes),
            // and each session's probe refuses visibly when the driver does not
            // offer that format. Other depths and chroma (4:2:2, mono) are
            // refused here, visibly, and never silently copied through another
            // path. Every picture's shape is validated before any of them is
            // decoded, so a refused shape cannot leave an earlier picture of
            // the same AU already queued.
            // (`display_*, coded_*, ten_bit` below are per-picture.)
            let mut shapes: Vec<(u32, u32, u32, u32, bool, bool)> =
                Vec::with_capacity(pictures.len());
            for shape_parsed in &pictures {
                let shape = match shape_parsed {
                    Parsed::H264(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        info.params.chroma_format_idc == 1
                            && matches!(
                                (info.params.bit_depth_luma, info.params.bit_depth_chroma),
                                (8, 8) | (10, 10)
                            ),
                        info.params.bit_depth_luma == 10,
                    ),
                    Parsed::Hevc(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        hevc_shape_supported(&info.params),
                        info.params.bit_depth_luma_minus8 == 2,
                    ),
                    Parsed::Av1(info) => (
                        info.frame.render_width,
                        info.frame.render_height,
                        info.frame.frame_width,
                        info.frame.frame_height,
                        matches!(info.params.bit_depth, 8 | 10)
                            && !info.params.mono_chrome
                            && ((info.params.chroma_subsampling_x
                                && info.params.chroma_subsampling_y)
                                || (info.params.seq_profile == 1
                                    && !info.params.chroma_subsampling_x
                                    && !info.params.chroma_subsampling_y)),
                        info.params.bit_depth == 10,
                    ),
                };
                if !shape.4 {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(match self.codec {
                        Codec::Hevc => "native Vulkan HEVC only decodes 8- or 10-bit \
                         4:2:0/4:4:4 (other depths and chroma are refused here, not copied)"
                            .to_owned(),
                        Codec::Av1 => "native Vulkan AV1 only decodes 8- or 10-bit \
                         4:2:0/4:4:4 (other depths and chroma are refused here, not copied)"
                            .to_owned(),
                        _ => "native Vulkan video only decodes 8- or 10-bit 4:2:0 H.264".to_owned(),
                    });
                }
                shapes.push(shape);
            }
            // Whether any picture of this AU was already submitted in this
            // attempt: a parameter-change rebuild below re-parses and
            // re-decodes the whole AU, so it is only sound before the first
            // submit (see the `ParameterChange` arm).
            let mut submitted_any = false;
            for (parsed, shape) in pictures.iter().zip(&shapes) {
                let (display_w, display_h, coded_w, coded_h, _supported_shape, ten_bit) = *shape;
                let sei = match parsed {
                    Parsed::H264(info) => info.sei,
                    Parsed::Hevc(info) => info.sei,
                    Parsed::Av1(info) => info.sei,
                };
                // The picture's parsed transfer rides its `VkMeta`
                // (`meta_color_trc`): 18 for HLG, which the presenter routes
                // to its HLG plane-shader draw — accepted on every access
                // unit, including a mid-stream switch after the session
                // opened, never refused here.
                let transfer = parsed_transfer_characteristics(parsed);

                if self.session.is_none() {
                    // Sized for this stream's access units (the packed slices of one AU), clamped
                    // so a small stream does not allocate the verification path's 8 MiB blindly.
                    let capacity = (frame.data().len() * 2).clamp(1 << 20, 64 << 20);
                    // The session decodes on the renderer's own Vulkan device, so the presenter
                    // can sample its pictures there; without that device there is nothing to
                    // present on, and the rung refuses visibly (sticky FFmpeg fallback).
                    if self.gpu == 0 {
                        return Err(
                        "native Vulkan video needs the GPU renderer's Vulkan device, which this \
                     renderer does not have"
                            .into(),
                    );
                    }
                    // SAFETY: `gpu` is the renderer's live SDL GPU device, kept alive by the
                    // renderer for the stream's life (see `shared_device`).
                    let shared = unsafe { shared_device(self.gpu as *mut c_void, self.codec) }
                        .map_err(|error| format!("native Vulkan video session refused: {error}"))?;
                    let session = match (&self.codec, parsed) {
                        (Codec::H264, Parsed::H264(info)) => {
                            let session =
                                H264Session::open_on_device(&info.params, capacity, shared)
                                    .map_err(|error| {
                                        format!("native Vulkan video session refused: {error}")
                                    })?;
                            eprintln!(
                                "nightjar: video decoder h264 native vulkan (direct, {})",
                                session.mode()
                            );
                            NativeSession::H264(Box::new(session))
                        }
                        (Codec::Hevc, Parsed::Hevc(info)) => {
                            let session =
                                HevcSession::open_on_device(&info.params, capacity, shared)
                                    .map_err(|error| {
                                        format!("native Vulkan video session refused: {error}")
                                    })?;
                            eprintln!(
                                "nightjar: video decoder hevc native vulkan (direct, {})",
                                session.mode()
                            );
                            NativeSession::Hevc(Box::new(session))
                        }
                        (Codec::Av1, Parsed::Av1(info)) => {
                            let session =
                                Av1Session::open_on_device(&info.params, capacity, shared)
                                    .map_err(|error| {
                                        format!("native Vulkan video session refused: {error}")
                                    })?;
                            eprintln!(
                                "nightjar: video decoder av1 native vulkan (direct, {})",
                                session.mode()
                            );
                            NativeSession::Av1(Box::new(session))
                        }
                        _ => return Err("native Vulkan parsed codec mismatch".to_owned()),
                    };
                    arm_stall_since(&mut self.stall_since_us, started);
                    self.session = Some(session);
                }

                // `Ok(None)` is HEVC-only: decoded as a reference, marked
                // not-for-output by the bitstream (see the `Ok(None)` arm below).
                let shared = &self.shared;
                let session = self.session.as_mut().expect("opened above");
                let initial = decode_vk_picture(session, frame.data(), parsed);
                let attempted = retry_while_full(
                    initial,
                    || shared.evict_oldest(),
                    || decode_vk_picture(session, frame.data(), parsed),
                );
                match attempted {
                    Ok(Some(decoded)) => {
                        submitted_any = true;
                        if parsed_picture_is_shown(parsed) {
                            // Queue this shown picture now (a multi-picture AU
                            // may queue several, each with its own shape/meta);
                            // hidden AV1 frames fall through and their lease
                            // drops at the end of the iteration, returning the
                            // output slot while the DPB keeps the picture.
                            // `decoded` + stall-clear stay at the entry poll's
                            // GPU confirmation (above); presented-picture
                            // accounting (decode window, queueing) stays at
                            // submit, as the presenter waits the lease timeline
                            // itself.
                            let ready = session::now_us();
                            let fps_millihz =
                                self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
                            let mut timing = lock(&self.shared.decode_window);
                            if timing.samples == 0 {
                                timing.first_us = ready;
                            }
                            timing.last_us = ready;
                            timing.samples += 1;
                            timing.queue_us += started.saturating_sub(frame.enqueue_time_us);
                            let budget_us = 2_000_000_000 / u64::from(fps_millihz);
                            timing.late +=
                                u32::from(ready.saturating_sub(frame.enqueue_time_us) >= budget_us);
                            drop(timing);

                            let setup = self.setup;
                            let pts =
                                (i64::from(frame.number) << 32) | i64::from(frame.rtp_timestamp);
                            let (width, height) = (
                                i32::try_from(display_w).unwrap_or(setup.width),
                                i32::try_from(display_h).unwrap_or(setup.height),
                            );
                            let (coded_width, coded_height) = (
                                i32::try_from(coded_w).unwrap_or(width),
                                i32::try_from(coded_h).unwrap_or(height),
                            );
                            let visible = (width < coded_width || height < coded_height)
                                .then_some((width.max(0), height.max(0)));
                            let meta = VkMeta {
                                width,
                                height,
                                coded_width,
                                coded_height,
                                format: decoded.lease.format(),
                                ten_bit,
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
                                color_trc: meta_color_trc(transfer),
                                hdr10_plus_peak: sei.hdr10_plus_peak,
                                dolby_vision: sei.dolby_vision,
                                session_generation: decoded.lease.generation(),
                            };
                            self.shared.queue(Decoded {
                                picture: Picture::VkVideo {
                                    lease: decoded.lease,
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
                        }
                    }
                    Ok(None) => {
                        // HEVC decoded-but-not-for-output: submitted as a reference
                        // by the session, but nothing is queued or leased for
                        // presentation and no IDR is asked. The shared `decoded`
                        // counter and the stall clock advance only when the GPU
                        // confirms this submit (next frame's entry poll), never on
                        // submit return; the pacing window samples only presented
                        // pictures, so it is untouched. The AU's remaining
                        // pictures (if any) still decode.
                        submitted_any = true;
                    }
                    Err(DecodeFail::Full) => {
                        // Every output image stayed leased even after draining queued
                        // backlog: drop this AU, request an IDR, and skip predicted frames
                        // until one arrives instead of corrupting references into a fatal
                        // FFmpeg fallback. A genuinely wedged presenter still hits the
                        // 1.5 s `SILENT_STALL_US` bound above.
                        arm_stall_since(&mut self.stall_since_us, started);
                        self.shared
                            .counters
                            .replaced
                            .fetch_add(1, Ordering::Relaxed);
                        self.awaiting_idr = true;
                        if !self.said_full {
                            self.said_full = true;
                            eprintln!(
                                "nightjar: native Vulkan video: output ring full after eviction, dropping frame and requesting IDR"
                            );
                        }
                        return Ok(DecodeStatus::NeedIdr);
                    }
                    Err(DecodeFail::ParameterChange(message)) => {
                        // In-rung rebuild, once: a parameter-identity change on a
                        // keyframe AU carries the new parameter sets, so a fresh
                        // parser + session can decode this same AU. A non-keyframe, or
                        // a second failure after the rebuild, is the sticky fallback
                        // exactly as before (`rebuilt` is the once-guard; the retry's
                        // own failure lands here with it set).
                        // `!submitted_any`: the rebuild re-parses and re-decodes
                        // the whole AU, which is only sound before its first
                        // picture was submitted (a later picture's rebuild would
                        // queue the earlier ones twice).
                        if !rebuilt
                            && !submitted_any
                            && super::rebuild_decision(
                                super::RebuildKind::ParameterChange,
                                parsed_is_keyframe(parsed, frame.frame_type),
                            )
                        {
                            eprintln!(
                                "nightjar: native Vulkan video parameter change on a keyframe ({message}); rebuilding the session and retrying this access unit once"
                            );
                            self.reset_for_rebuild();
                            rebuilt = true;
                            continue 'attempt;
                        }
                        self.shared
                            .counters
                            .decode_errors
                            .fetch_add(1, Ordering::Relaxed);
                        return Err(message);
                    }
                    Err(DecodeFail::StaleDpb(message)) => {
                        if self.awaiting_idr
                            && !rebuilt
                            && !submitted_any
                            && parsed_is_keyframe(parsed, frame.frame_type)
                        {
                            eprintln!(
                                "nightjar: native Vulkan video stale DPB on recovery keyframe ({message}); rebuilding session once"
                            );
                            self.reset_for_rebuild();
                            rebuilt = true;
                            continue 'attempt;
                        }
                        self.shared
                            .counters
                            .decode_errors
                            .fetch_add(1, Ordering::Relaxed);
                        return Err(message);
                    }
                    Err(DecodeFail::Fatal(message)) => {
                        self.shared
                            .counters
                            .decode_errors
                            .fetch_add(1, Ordering::Relaxed);
                        return Err(message);
                    }
                }
            } // for (parsed, shape) in pictures
            self.awaiting_idr = false;
            // Every picture of the AU decoded (or was not for output); the
            // AU's decode time counts once, however many pictures it carried.
            let ready = session::now_us();
            self.shared
                .counters
                .decode_us_total
                .fetch_add(ready.saturating_sub(started), Ordering::Relaxed);
            return Ok(DecodeStatus::Ok);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_override_is_tri_state() {
        use std::ffi::OsStr;
        assert_eq!(
            super::super::native_env_override(Some(OsStr::new("1"))),
            Some(true),
            "\"1\" forces the rung on"
        );
        assert_eq!(
            super::super::native_env_override(Some(OsStr::new("0"))),
            Some(false),
            "\"0\" forces the rung off"
        );
        for value in [
            None,
            Some(OsStr::new("")),
            Some(OsStr::new("true")),
            Some(OsStr::new("01")),
            Some(OsStr::new("1 ")),
            Some(OsStr::new(" 1")),
        ] {
            assert_eq!(
                super::super::native_env_override(value),
                None,
                "{value:?} defers to the setting"
            );
        }
        // The environment wins over the setting both ways; silence defers to it.
        assert!(super::super::resolve_native_decoders(Some(true), false));
        assert!(!super::super::resolve_native_decoders(Some(false), true));
        assert!(super::super::resolve_native_decoders(None, true));
        assert!(!super::super::resolve_native_decoders(None, false));
    }

    #[test]
    fn env_read_is_cached_after_the_first_read() {
        use std::cell::Cell;
        use std::sync::OnceLock;
        let cell = OnceLock::new();
        let reads = Cell::new(0u32);
        assert_eq!(
            super::super::native_env_cached(&cell, || {
                reads.set(reads.get() + 1);
                Some(true)
            }),
            Some(true),
            "the first read's value is the cached one"
        );
        // A second read must neither run its source nor change the value: this
        // fails if the caching cell is ever bypassed.
        assert_eq!(
            super::super::native_env_cached(&cell, || {
                reads.set(reads.get() + 1);
                Some(false)
            }),
            Some(true),
            "the cached value survives a later differing source"
        );
        assert_eq!(reads.get(), 1, "the environment source ran exactly once");
    }

    #[test]
    fn rung_gate_needs_every_condition() {
        // (native_on, codec, ten_bit, chroma444, packing, refused, presenter_ready)
        let base = (true, Codec::H264, false, false, 0u8, false, true);
        let run = |gate: &dyn Fn(bool, Codec, bool, bool, u8, bool, bool) -> bool| {
            gate(base.0, base.1, base.2, base.3, base.4, base.5, base.6)
        };
        assert!(run(&rung_eligible), "all conditions met opens the rung");
        assert!(
            rung_eligible(base.0, Codec::Hevc, base.2, base.3, base.4, base.5, base.6),
            "HEVC 8-bit opens the rung like H.264"
        );
        assert!(
            !rung_eligible(false, base.1, base.2, base.3, base.4, base.5, base.6),
            "native decoders off"
        );
        assert!(
            rung_eligible(base.0, Codec::Av1, base.2, base.3, base.4, base.5, base.6),
            "AV1 8-bit opens the rung like H.264/HEVC"
        );
        // 10-bit opens the rung for every codec: the presenter matrix accepts the
        // 10-bit two-plane format at a 10-bit planes depth, and the session probe
        // refuses visibly where the driver does not offer that format.
        for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
            assert!(
                rung_eligible(base.0, codec, true, base.3, base.4, base.5, base.6),
                "{codec:?} 10-bit opens the rung like its 8-bit self"
            );
        }
        // Unpacked 4:4:4 opens for HEVC/AV1 at both depths (planar two-plane
        // Vulkan formats, sampled by the 4:4:4 presenter); H.264 4:4:4 and
        // packed 4:4:4 (any codec) stay excluded.
        for codec in [Codec::Hevc, Codec::Av1] {
            for ten_bit in [false, true] {
                assert!(
                    rung_eligible(base.0, codec, ten_bit, true, 0, base.5, base.6),
                    "{codec:?} unpacked 4:4:4 opens (ten_bit={ten_bit})"
                );
                assert!(
                    !rung_eligible(base.0, codec, ten_bit, true, 1, base.5, base.6),
                    "{codec:?} packed 4:4:4 stays excluded (ten_bit={ten_bit})"
                );
            }
        }
        assert!(
            !rung_eligible(base.0, Codec::H264, base.2, true, base.4, base.5, base.6),
            "H.264 4:4:4"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, 1, base.5, base.6),
            "packed"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, true, base.6),
            "refused"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, base.5, false),
            "presenter cannot sample yet"
        );
    }

    #[test]
    fn stall_clock_arms_once_and_keeps_running() {
        // Pictureless submits (including the PipelineFull drop) start the clock;
        // later ones continue it rather than restarting the 1.5 s bound.
        let mut stall = None;
        arm_stall_since(&mut stall, 100);
        assert_eq!(stall, Some(100), "first pictureless submit arms the clock");
        arm_stall_since(&mut stall, 5_000);
        assert_eq!(stall, Some(100), "later submits do not restart it");
        stall = None;
        arm_stall_since(&mut stall, 9_000);
        assert_eq!(
            stall,
            Some(9_000),
            "a decoded picture cleared it; next arms fresh"
        );
    }

    #[test]
    fn stall_clears_on_gpu_confirmation_not_on_submit() {
        // Async regression: `decode_picture` returning (submit acknowledged)
        // must not advance the shared counter or clear the stall clock —
        // only the session's confirmed count moving does. Simulated at the
        // pure-delta level the entry poll applies.
        let mut applied = 0u64;
        let mut stall = None;
        arm_stall_since(&mut stall, 100);
        // A submit acknowledged with nothing yet confirmed: delta 0.
        let delta = confirmed_delta(applied, 0);
        assert_eq!(delta, 0);
        if delta > 0 {
            stall = None;
        }
        assert_eq!(
            stall,
            Some(100),
            "submit return alone never clears the stall"
        );
        // Next entry poll: the GPU confirmed two submits.
        let delta = confirmed_delta(applied, 2);
        assert_eq!(delta, 2, "both confirmations sync into the shared counter");
        applied = 2;
        if delta > 0 {
            stall = None;
        }
        assert_eq!(stall, None, "confirmation clears the stall clock");
        // A restarted session's smaller count applies nothing (no underflow).
        assert_eq!(confirmed_delta(applied, 1), 0);
    }

    #[test]
    fn hevc_not_for_output_attempt_queues_nothing_and_never_asks_idr() {
        // A not-for-output reference picture maps to Ok(None): the submit
        // tail queues no picture (only Some reaches the presenter queue;
        // the shared decoded counter advances later, on GPU confirmation),
        // and it is neither Full (counted replaced) nor Fatal (sticky
        // fallback / IDR request). The next output picture still presents
        // as Some.
        let outcomes: Vec<Option<()>> = [hevc_attempt(Ok(None::<()>)), hevc_attempt(Ok(Some(())))]
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .expect("neither attempt fails");
        assert_eq!(outcomes, vec![None, Some(())]);

        assert!(matches!(
            hevc_attempt(Err::<Option<()>, _>(VkHevcDecodeError::PipelineFull)),
            Err(DecodeFail::Full)
        ));
        assert!(matches!(
            hevc_attempt(Err::<Option<()>, _>(VkHevcDecodeError::BadParams("x"))),
            Err(DecodeFail::Fatal(_))
        ));
        // A fingerprint refusal is the parameter-change retry, not the fallback.
        assert!(matches!(
            hevc_attempt(Err::<Option<()>, _>(VkHevcDecodeError::ParameterChange(
                "SPS redefined"
            ))),
            Err(DecodeFail::ParameterChange(_))
        ));
    }

    #[test]
    fn param_change_classifiers_match_only_the_session_identity_refusals() {
        // The typed ParameterChange variant of each session's identity check
        // (vk_decode decode_picture, vk_decode_hevc fingerprint refusal,
        // vk_decode_av1 sequence check) classifies as ParameterChange; the
        // same wording carried by BadParams, every other BadParams, and every
        // non-BadParams variant stays Other, so a malformed picture can never
        // trigger a rebuild and classification never depends on the message.
        use super::super::RebuildKind;
        for why in ["new SPS/PPS ids", "new contents under the same ids"] {
            assert_eq!(
                h264_rebuild_kind(&VkDecodeError::ParameterChange(why)),
                RebuildKind::ParameterChange,
                "H.264 identity refusal: {why}"
            );
            assert_eq!(
                h264_rebuild_kind(&VkDecodeError::BadParams(why)),
                RebuildKind::Other,
                "H.264 BadParams wording must not classify: {why}"
            );
        }
        for error in [
            VkDecodeError::BadParams("picture carries no H.264 session parameters"),
            VkDecodeError::PipelineFull,
            VkDecodeError::Timeout,
            VkDecodeError::Overflow,
        ] {
            assert_eq!(
                h264_rebuild_kind(&error),
                RebuildKind::Other,
                "H.264 non-identity refusal: {error:?}"
            );
        }
        for why in ["VPS redefined", "PPS redefined", "SPS redefined"] {
            assert_eq!(
                hevc_rebuild_kind(&VkHevcDecodeError::ParameterChange(why)),
                RebuildKind::ParameterChange,
                "HEVC identity refusal: {why}"
            );
            assert_eq!(
                hevc_rebuild_kind(&VkHevcDecodeError::BadParams(why)),
                RebuildKind::Other,
                "HEVC BadParams wording must not classify: {why}"
            );
        }
        for error in [
            VkHevcDecodeError::BadParams(
                "the picture's used reference count exceeds the device's probed \
                 max active reference pictures",
            ),
            VkHevcDecodeError::PipelineFull,
            VkHevcDecodeError::Timeout,
            VkHevcDecodeError::MissingReference(3),
        ] {
            assert_eq!(
                hevc_rebuild_kind(&error),
                RebuildKind::Other,
                "HEVC non-identity refusal: {error:?}"
            );
        }
        assert_eq!(
            av1_rebuild_kind(&VkAv1DecodeError::ParameterChange("sequence changed")),
            RebuildKind::ParameterChange
        );
        assert_eq!(
            av1_rebuild_kind(&VkAv1DecodeError::BadParams("sequence changed")),
            RebuildKind::Other,
            "AV1 BadParams wording must not classify"
        );
        for error in [
            VkAv1DecodeError::BadParams("AV1 order_hint_bits_minus_1 out of u8 range"),
            VkAv1DecodeError::PipelineFull,
            VkAv1DecodeError::MissingReference,
        ] {
            assert_eq!(
                av1_rebuild_kind(&error),
                RebuildKind::Other,
                "AV1 non-identity refusal: {error:?}"
            );
        }
        // And the shared decision composes: identity change + keyframe only.
        assert!(super::super::rebuild_decision(
            h264_rebuild_kind(&VkDecodeError::ParameterChange("new SPS/PPS ids")),
            true
        ));
        assert!(!super::super::rebuild_decision(
            h264_rebuild_kind(&VkDecodeError::ParameterChange("new SPS/PPS ids")),
            false
        ));
    }

    #[test]
    fn parsed_keyframe_detection_reads_each_codec_shape() {
        // First AU of each bundled clip is the keyframe carrying the parameter
        // sets; the host's own IDR marking also counts on its own. (Parsed
        // field shapes, exercised through the real parsers — no GPU session.)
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

        let av1 = crate::mp4::read(crate::latency_bench::AV1_CLIP)
            .expect("bundled AV1 clip")
            .samples;
        let mut av1_parser = Av1Parser::new();
        let key = av1_parser
            .parse_access_unit(&av1[0])
            .expect("first AV1 AU parses");
        assert_eq!(key.frame.frame_type, Av1FrameType::KeyFrame);
        let parsed = Parsed::Av1(Box::new(key));
        assert!(
            parsed_is_keyframe(&parsed, FrameType::P),
            "AV1 KeyFrame counts"
        );
        let inter = av1_parser
            .parse_access_unit(&av1[1])
            .expect("second AV1 AU parses");
        assert!(
            !parsed_is_keyframe(&Parsed::Av1(Box::new(inter)), FrameType::P),
            "an AV1 inter frame is no keyframe (host marking still counts above)"
        );
    }

    #[test]
    fn av1_hidden_pictures_are_decoded_but_never_shown() {
        // A coded hidden frame (`show_frame` clear) is a reference only; the
        // show-existing header presenting it and a coded shown frame are
        // presented. H.264/HEVC `Some` pictures are always shown.
        let samples = crate::mp4::read(crate::latency_bench::AV1_CLIP)
            .expect("bundled AV1 clip")
            .samples;
        let mut parser = Av1Parser::new();
        let shown = parser
            .parse_access_unit(&samples[0])
            .expect("first AV1 AU parses");
        assert!(shown.frame.show_frame, "the bench clip's key frame shows");
        assert!(
            parsed_picture_is_shown(&Parsed::Av1(Box::new(shown.clone()))),
            "a coded show_frame picture is shown"
        );
        let mut hidden = shown.clone();
        hidden.frame.show_frame = false;
        assert!(
            !parsed_picture_is_shown(&Parsed::Av1(Box::new(hidden))),
            "a hidden coded frame is never queued"
        );
        let mut re_presented = shown;
        re_presented.frame.show_frame = false;
        re_presented.frame.show_existing_frame = true;
        assert!(
            parsed_picture_is_shown(&Parsed::Av1(Box::new(re_presented))),
            "a show-existing presentation is shown"
        );
    }

    #[test]
    fn meta_color_trc_carries_the_parsed_transfer() {
        // HLG is accepted on this rung and carried as 18 so the presenter's
        // HLG plane-shader route fires; PQ/SDR keep their values and an
        // undescribed transfer reads as 0, exactly as before.
        assert_eq!(meta_color_trc(Some(18)), 18, "HLG transfer 18");
        assert_eq!(meta_color_trc(Some(16)), 16, "PQ transfer 16");
        assert_eq!(meta_color_trc(Some(1)), 1, "BT.709 transfer 1");
        assert_eq!(
            meta_color_trc(None),
            0,
            "no colour description reads as unspecified, as before"
        );
    }

    #[test]
    fn hlg_is_carried_into_meta_from_the_parsed_transfer_characteristics() {
        // The bundled AV1 clip is SDR; signalling transfer 18 in its sequence
        // colour description makes the picture HLG, and that 18 is what the
        // meta carries (the presenter routing decision is pinned in
        // `present::tests`).
        let samples = crate::mp4::read(crate::latency_bench::AV1_CLIP)
            .expect("bundled AV1 clip")
            .samples;
        let mut parser = Av1Parser::new();
        let mut info = parser
            .parse_access_unit(&samples[0])
            .expect("first AV1 AU parses");
        assert_eq!(
            meta_color_trc(parsed_transfer_characteristics(&Parsed::Av1(Box::new(
                info.clone()
            )))),
            info.params
                .color_description_present_flag
                .then_some(u32::from(info.params.transfer_characteristics))
                .map_or(0, |t| t as i32),
            "the SDR clip carries its own parsed transfer"
        );
        info.params.color_description_present_flag = true;
        info.params.transfer_characteristics = 18;
        assert_eq!(
            meta_color_trc(parsed_transfer_characteristics(&Parsed::Av1(Box::new(
                info
            )))),
            18,
            "described transfer 18 (HLG) is carried into the meta"
        );
    }

    #[test]
    fn presenter_wiring_matches_the_sampling_entry() {
        // Real compile-time dependence, not a restatement of the flag: the
        // presenter's in-place sampling entry exists only in the Linux
        // presenter module, so referencing it fails the build if the entry
        // this rung relies on goes away.
        #[cfg(target_os = "linux")]
        {
            let _sampling_entry = crate::vulkan_video::Planes::sample_vk_image;
            assert!(
                presenter_wired(),
                "the Linux presenter samples native Vulkan pictures in place"
            );
        }
        #[cfg(not(target_os = "linux"))]
        assert!(
            !presenter_wired(),
            "no sampling entry off Linux: the rung stays refused"
        );
    }

    #[test]
    fn hevc_shape_accepts_444_and_rejects_separate_colour_plane() {
        let samples = crate::mp4::read(crate::latency_bench::HEVC_CLIP)
            .expect("bundled HEVC clip")
            .samples;
        let mut parser = HevcParser::new();
        let mut params = parser
            .parse_access_unit(&samples[0])
            .expect("first HEVC AU parses")
            .params;
        params.chroma_format_idc = 3;
        params.bit_depth_luma_minus8 = 0;
        params.bit_depth_chroma_minus8 = 0;
        params.separate_colour_plane_flag = false;
        assert!(hevc_shape_supported(&params));

        params.bit_depth_luma_minus8 = 2;
        params.bit_depth_chroma_minus8 = 2;
        assert!(hevc_shape_supported(&params));

        params.separate_colour_plane_flag = true;
        assert!(
            !hevc_shape_supported(&params),
            "separate_colour_plane_flag (4:4:4 planar 3-plane) is not 2-plane"
        );
    }

    #[test]
    fn retry_while_full_evicts_until_slot_frees_or_queue_empties() {
        let mut evicts = 0usize;
        let mut attempts = 0usize;
        let recovered = retry_while_full(
            Err(DecodeFail::Full),
            || {
                evicts += 1;
                evicts <= 3
            },
            || {
                attempts += 1;
                if attempts < 2 {
                    Err(DecodeFail::Full)
                } else {
                    Ok(42usize)
                }
            },
        );
        assert!(matches!(recovered, Ok(42)));
        assert_eq!(evicts, 2, "evicts only until retry succeeds");
        assert_eq!(attempts, 2);

        let mut evicts_empty = 0usize;
        let exhausted: Result<(), DecodeFail> = retry_while_full(
            Err(DecodeFail::Full),
            || {
                evicts_empty += 1;
                false
            },
            || unreachable!("should not retry when eviction returns false"),
        );
        assert!(matches!(exhausted, Err(DecodeFail::Full)));
        assert_eq!(evicts_empty, 1);

        let mut stale_evicts = 0usize;
        let stale: Result<(), DecodeFail> = retry_while_full(
            Err(DecodeFail::Full),
            || {
                stale_evicts += 1;
                true
            },
            || Err(DecodeFail::StaleDpb("missing ref".into())),
        );
        assert!(matches!(stale, Err(DecodeFail::StaleDpb(_))));
        assert_eq!(stale_evicts, 1, "stops evicting on non-Full error");
    }
}
