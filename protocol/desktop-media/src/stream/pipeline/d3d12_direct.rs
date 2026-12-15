//! Native D3D12VA (H.264/HEVC/AV1) pipeline driver (only when native decoders are
//! enabled — the `native_decoders` setting, with `NIGHTJAR_NATIVE_DECODER` overriding;
//! Windows): the synchronous counterpart of `vk_direct` — access units go through Phase
//! 1's parser into the Phase 3 `d3d12_decode` session, and each decoded picture is queued
//! as [`Picture::D3d12Video`] with its output lease. The session opens lazily on the
//! first parseable access unit (the SPS/PPS it needs live there, as the VT session's
//! do), and every failure — parse, open, decode, stall — is an `Err` the caller turns
//! into the sticky FFmpeg fallback, never a silent decoder switch. The one failure
//! that does not fall back is a parameter-set change (the `SessionSizing` check for
//! H.264, the params-identity checks for HEVC/AV1) on a keyframe access unit: the
//! session and parser state are dropped and rebuilt fresh, and the same access unit
//! is retried exactly once on the new session (see `submit_frame`); a retry failure,
//! or a parameter change on a non-keyframe, keeps the sticky fallback.
//!
//! The rung opens only when the presenter can show the session's pictures: the session
//! decodes on a D3D12 device created on the presenter (D3D11) device's own DXGI adapter
//! (`Session::open_on_device`), and the presenter waits the lease's fence, opens the
//! leased resource's shared handle as an `ID3D11Texture2D` on that presenter device and
//! copies slice 0 into the video texture (`upload_d3d12`). Both halves exist on Windows;
//! elsewhere this module is not compiled and no GPU decode runs.
//!
//! Depths: H.264 is 8-bit 4:2:0 only; HEVC and AV1 admit 8-bit (NV12) and 10-bit
//! (P010) 4:2:0, both presented by `upload_d3d12` as matched format pairs, plus
//! packed 4:4:4 (AYUV/Y410) when the stream negotiates packed chroma — unpacked
//! planar 4:4:4 stays refused (there is no such surface format) (12-bit refuses at
//! session open, taking the sticky FFmpeg fallback — never a downconvert).
//! AV1 additionally refuses its unrepresentable shapes visibly in `d3d12_decode`
//! (show-existing, film grain, frame ids). HEVC pictures with `pic_output_flag` clear
//! are decoded and kept as references but never queued, exactly like the Vulkan rung.
//!
//! Opening a session creates D3D12 video objects on the adapter: that is real GPU work
//! the opt-in switch asks for, never a side effect of merely building the pipeline.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use nightjar_core::sdp::COLOR_RANGE_FULL;
use nightjar_core::session::{self, DecodeStatus, VideoSetup};
use nightjar_core::video::{Frame, FrameType};

use super::{Decoded, Shared, lock};
use crate::media::{D3d12Meta, Picture};
use crate::native_decode::d3d12_decode::{D3d12DecodeError, OutputLease, Session};
use crate::native_decode::{Av1FrameType, Av1Parser, Codec, HevcParser, ParseError, Parser};

/// Maximum time without any decoded output while frames are being submitted before
/// declaring the native session stalled and falling back to FFmpeg (the VT/Vulkan bound).
const SILENT_STALL_US: u64 = 1_500_000;

/// Arms the silent-stall clock for a submit that produced no picture (here: a
/// `PipelineFull` drop) unless it is already running: the 1.5 s bound runs from the
/// first picture-less submit, and repeated drops must not restart it or the stall
/// would never fire. Pure so the predicate is testable without a session.
fn arm_stall(since: Option<u64>, started_us: u64) -> Option<u64> {
    since.or(Some(started_us))
}

/// Newly GPU-confirmed decodes since `applied` was last synced into the shared
/// counter: saturating, so a restarted session's smaller count applies nothing
/// rather than underflowing. Pure.
fn confirmed_delta(applied: u64, confirmed: u64) -> u64 {
    confirmed.saturating_sub(applied)
}

/// Whether the presenter can show native D3D12VA pictures: `upload_d3d12` in the
/// presenter waits the lease's fence, opens its shared handle on the presenter D3D11
/// device and copies slice 0 into the video texture. That branch exists on Windows
/// (this module's only platform), so — mirroring `vk_direct::presenter_wired` — the
/// rung is wired exactly where the presenting entry is.
pub(super) fn d3d12_presenter_wired() -> bool {
    const UPLOAD_D3D12_WIRED: bool = true;
    cfg!(windows) && UPLOAD_D3D12_WIRED
}

/// The native rung's pure gate: native decoders on (the shared resolver,
/// `pipeline::native_decoders_enabled`: the `native_decoders` setting, overridden by
/// `NIGHTJAR_NATIVE_DECODER`), one of the codecs the session opens, a depth the session
/// presents (8-bit for every codec; 10-bit only for HEVC/AV1, whose P010 pictures the
/// presenter shows — 10-bit H.264 and any 12-bit stream the setup flags as 10-bit are
/// refused at the session open below and fall back stickily), either plain 4:2:0
/// unpacked or packed 4:4:4 (`chroma_packing == 1`) for HEVC/AV1 (the packed AYUV/Y410
/// surface the presenter draws through the 4:4:4 surface entry; unpacked planar
/// 4:4:4 has no surface format and stays refused, as does any H.264 4:4:4), not
/// refused this stream, and a presenter that can show the session's pictures on a
/// presenter D3D11 device.
#[allow(clippy::too_many_arguments)]
pub(super) fn rung_eligible(
    native_on: bool,
    codec: Codec,
    ten_bit: bool,
    chroma444: bool,
    chroma_packing: u8,
    refused: bool,
    presenter_ready: bool,
) -> bool {
    let packed444 = chroma444 && chroma_packing == 1 && matches!(codec, Codec::Hevc | Codec::Av1);
    native_on
        && matches!(codec, Codec::H264 | Codec::Hevc | Codec::Av1)
        && (!ten_bit || matches!(codec, Codec::Hevc | Codec::Av1))
        && ((!chroma444 && chroma_packing == 0) || packed444)
        && !refused
        && presenter_ready
}

/// The `D3d12Meta.format_name` for a picture's leased-resource format: the packed
/// 4:4:4 formats by depth, else the 4:2:0 pair. Pure, so the meta/lease pairing the
/// presenter checks is testable without a session.
fn d3d12_meta_format_name(chroma444: bool, ten_bit: bool) -> &'static str {
    match (chroma444, ten_bit) {
        (true, true) => "y410",
        (true, false) => "ayuv",
        (false, true) => "p010",
        (false, false) => "nv12",
    }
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

/// One parsed access unit, codec-shaped as its parser produced it. Variants are boxed
/// because the info types are large and only one codec is live per stream.
enum Parsed {
    H264(Box<crate::native_decode::PictureInfo>),
    Hevc(Box<crate::native_decode::HevcPictureInfo>),
    Av1(Box<crate::native_decode::Av1PictureInfo>),
}

/// The parsed picture's signalled transfer characteristics, when its colour
/// description is present: H.264/HEVC from the SPS VUI, AV1 from the sequence colour
/// config. `VideoSetup` carries no transfer (only the negotiated format mask,
/// `color_space` = matrix, and `color_range`), so the bitstream is the rung's only
/// colour-transfer source — carried into each picture's `D3d12Meta`
/// (`meta_color_trc`), where the presenter's `shows_hdr`/`picture_transfer` read
/// transfer 18 (HLG) as HLG.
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

/// The `color_trc` a D3D12VA picture's meta carries for its parsed VUI transfer
/// (mirroring the V4L2 rung): the signalled value — 18 for HLG, so the presenter's
/// HLG draw (`hlg_frame` -> `picture_transfer`) fires on the copied texture — or
/// 0 (unspecified) when the bitstream describes no colour.
fn meta_color_trc(transfer: Option<u32>) -> i32 {
    transfer.map_or(0, |t| t as i32)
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

/// A D3D12 device on the presenter D3D11 device's adapter, for
/// [`Session::open_on_device`]: the presenter's device read through its DXGI adapter
/// (the same adapter the shared-handle open later requires), never adapter 0 by guess.
///
/// # Safety
/// `raw` must be the presenting thread's live `ID3D11Device` (the pipeline's
/// `Hardware::D3d11` device), kept alive by the renderer for the stream's life.
unsafe fn d3d12_device_for_presenter(
    raw: *mut c_void,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Device, String> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D11::ID3D11Device;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
    use windows::core::{IUnknown, Interface};

    // SAFETY: Caller guarantees `raw` is the renderer's live D3D11 device.
    unsafe {
        let presenter = ID3D11Device::from_raw_borrowed(&raw)
            .ok_or("the presenter has no Direct3D 11 device to decode beside")?;
        let dxgi: IDXGIDevice = presenter
            .cast()
            .map_err(|e| format!("querying IDXGIDevice on the presenter device: {e}"))?;
        let adapter: IDXGIAdapter = dxgi
            .GetAdapter()
            .map_err(|e| format!("reading the presenter device's DXGI adapter: {e}"))?;
        let adapter_unknown: IUnknown = adapter
            .cast()
            .map_err(|e| format!("querying IUnknown on the presenter adapter: {e}"))?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter_unknown, D3D_FEATURE_LEVEL_11_0, &mut device)
            .map_err(|e| format!("creating a D3D12 device on the presenter adapter: {e}"))?;
        device.ok_or_else(|| "D3D12CreateDevice returned no device".to_owned())
    }
}

/// Live native D3D12VA decoder state owned by [`super::Decoder`]. The first access unit
/// that parses opens the session; until then non-IDR pictures are dropped asking for a
/// key frame, as the VT/Vulkan drivers' session-less states do.
pub(super) struct D3d12Direct {
    setup: VideoSetup,
    shared: Arc<Shared>,
    /// The presenter's D3D11 device (the pipeline's `Hardware::D3d11` device) to decode
    /// beside, as a raw address so this state stays `Send` like the decoder it rides on;
    /// 0 when the renderer has none, which refuses the rung at the first frame.
    d3d11: usize,
    codec: Codec,
    parser: SendParser,
    hevc_parser: SendHevcParser,
    av1_parser: SendAv1Parser,
    session: Option<Session>,
    /// This session's confirmed-decode count already synced into
    /// `shared.counters.decoded` (stall accounting keys off GPU confirmation,
    /// never submit returns, under async submission).
    applied_confirmed: u64,
    stall_since_us: Option<u64>,
    said_full: bool,
    /// An unrecoverable `PipelineFull` dropped a frame: non-keyframes skip
    /// cleanly with `DecodeStatus::NeedIdr` until a keyframe clears the poison.
    awaiting_idr: bool,
    /// In-rung session rebuilds this stream (parameter change on a keyframe):
    /// counted for the log line, deliberately uncapped — see
    /// `pipeline::rebuild_decision`.
    rebuilds: u64,
}

impl D3d12Direct {
    pub(super) fn new(setup: VideoSetup, shared: Arc<Shared>, d3d11: *mut c_void) -> Self {
        let codec = native_codec_of(&setup);
        Self {
            setup,
            shared,
            d3d11: d3d11 as usize,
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
    /// lazily on that AU (a fresh session also clears any `PipelineFull`
    /// poison). The stall clock restarts with the new session (the
    /// session-open arm in `submit_frame`), the confirmed-count sync restarts
    /// at the new session's zero, and the shared counters keep running — the
    /// stream was never refused, so no `d3d12_refused` state is touched here.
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
    /// stream and the caller falls back to FFmpeg stickily; a picture whose output ring stays
    /// full after queue eviction is counted replaced and requests an IDR (`Ok(NeedIdr)`),
    /// skipping non-keyframes until a recovery keyframe arrives.
    pub(super) fn submit_frame(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        let now_us = session::now_us();
        // Stall accounting keys off GPU-confirmed decodes, never submit
        // returns: sync this session's confirmed count into the shared
        // `decoded` counter first (a confirmation clears the stall clock; a
        // submit that merely queued does not).
        if let Some(session) = self.session.as_mut() {
            let delta = confirmed_delta(self.applied_confirmed, session.confirmed_decoded());
            if delta > 0 {
                self.applied_confirmed += delta;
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
            return Err("native D3D12VA produced no decoded frames within 1.5 s".into());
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
        // below, queueing only the shown ones (the session returns `None`
        // for hidden frames). H.264/HEVC carry one picture per AU, as before.
        'attempt: loop {
            let parsed_result: Result<Vec<Parsed>, ParseError> = match self.codec {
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
                    if (self.session.is_none()
                        || self.awaiting_idr
                        || self.session.as_ref().is_some_and(Session::is_poisoned))
                        && !rebuilt
                        && frame.frame_type != FrameType::Idr
                    {
                        // Waiting for a keyframe (no session yet or recovering from a
                        // PipelineFull drop) and this is not an IDR. (`!rebuilt`: a
                        // fresh parser that cannot re-parse the retry AU has spent the
                        // one rebuild — that is the sticky fallback below.)
                        self.stall_since_us = arm_stall(self.stall_since_us, started);
                        return Ok(DecodeStatus::NeedIdr);
                    }
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(format!(
                        "native D3D12VA {} could not parse the access unit: {error}",
                        codec_label(self.codec)
                    ));
                }
            };
            let au_is_keyframe = pictures
                .iter()
                .any(|parsed| parsed_is_keyframe(parsed, frame.frame_type));
            if self.awaiting_idr && !au_is_keyframe {
                self.stall_since_us = arm_stall(self.stall_since_us, started);
                return Ok(DecodeStatus::NeedIdr);
            }
            // Shape gate per picture: 4:2:0, or packed 4:4:4 on the packed rung,
            // with a session-presented depth. H.264 is 8-bit 4:2:0 only (a 10-bit
            // or 4:4:4 H.264 AU refuses here); HEVC/AV1 admit 8 and 10 bits here
            // and let the session open refuse 12-bit visibly (sticky FFmpeg
            // fallback, never a downconvert). Every picture's shape is validated
            // before any of them is decoded, so a refused shape cannot leave an
            // earlier picture of the same AU already queued. (`display_*, coded_*,
            // ten_bit, chroma444` below are per-picture; `ten_bit` is truthful from
            // the parsed depth — exactly 10 bits — and both ride `D3d12Meta`.)
            let mut shapes: Vec<(u32, u32, u32, u32, bool, bool, bool)> =
                Vec::with_capacity(pictures.len());
            for shape_parsed in &pictures {
                let shape = match shape_parsed {
                    Parsed::H264(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        info.params.chroma_format_idc == 1
                            && info.params.bit_depth_luma == 8
                            && info.params.bit_depth_chroma == 8,
                        info.params.bit_depth_luma == 10,
                        false,
                    ),
                    Parsed::Hevc(info) => (
                        info.params.display_width,
                        info.params.display_height,
                        info.params.coded_width,
                        info.params.coded_height,
                        matches!(info.params.chroma_format_idc, 1 | 3)
                            && !info.params.separate_colour_plane_flag
                            && info.params.bit_depth_luma_minus8
                                == info.params.bit_depth_chroma_minus8,
                        info.params.bit_depth_luma_minus8 == 2,
                        info.params.chroma_format_idc == 3,
                    ),
                    Parsed::Av1(info) => (
                        info.frame.render_width,
                        info.frame.render_height,
                        info.frame.frame_width,
                        info.frame.frame_height,
                        !info.params.mono_chrome
                            && ((info.params.chroma_subsampling_x
                                && info.params.chroma_subsampling_y)
                                || (info.params.seq_profile == 1
                                    && !info.params.chroma_subsampling_x
                                    && !info.params.chroma_subsampling_y)),
                        info.params.bit_depth == 10,
                        info.params.seq_profile == 1
                            && !info.params.chroma_subsampling_x
                            && !info.params.chroma_subsampling_y,
                    ),
                };
                if !shape.4 {
                    self.shared
                        .counters
                        .decode_errors
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(match self.codec {
                        Codec::Hevc => "native D3D12VA only decodes 4:2:0 or packed 4:4:4 \
                         HEVC with equal luma/chroma depths this wave (12-bit refuses at \
                         session open; mono/4:2:2/other chroma is refused here, not copied)"
                            .to_owned(),
                        Codec::Av1 => "native D3D12VA only decodes 4:2:0 or packed 4:4:4 \
                         AV1 this wave (12-bit refuses at session open; mono/4:2:2/other \
                         chroma is refused here, not copied)"
                            .to_owned(),
                        _ => "native D3D12VA only decodes 8-bit 4:2:0 H.264".to_owned(),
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
                let (display_w, display_h, coded_w, coded_h, _supported_shape, ten_bit, chroma444) =
                    *shape;
                let sei = match parsed {
                    Parsed::H264(info) => info.sei,
                    Parsed::Hevc(info) => info.sei,
                    Parsed::Av1(info) => info.sei,
                };
                // The picture's parsed transfer rides its `D3d12Meta`
                // (`meta_color_trc`): 18 for HLG, which the presenter draws
                // as HLG on the copied texture — accepted on every access
                // unit, including a mid-stream colour-description switch,
                // never refused here.
                let transfer = parsed_transfer_characteristics(parsed);

                if self.session.is_none() {
                    // The session decodes beside the presenter device, so the presenter can open
                    // its pictures' shared handles on that device; without that device there is
                    // nothing to present on, and the rung refuses visibly (sticky FFmpeg fallback).
                    if self.d3d11 == 0 {
                        return Err(
                            "native D3D12VA needs the presenter's Direct3D 11 device, which this \
                     renderer does not have"
                                .into(),
                        );
                    }
                    // SAFETY: `d3d11` is the renderer's live D3D11 device, kept alive by the
                    // renderer for the stream's life (see `d3d12_device_for_presenter`).
                    let device =
                        unsafe { d3d12_device_for_presenter(self.d3d11 as *mut c_void) }
                            .map_err(|error| format!("native D3D12VA session refused: {error}"))?;
                    let (session, label) = match (&self.codec, parsed) {
                        (Codec::H264, Parsed::H264(info)) => (
                            Session::open_on_device(device, &info.params),
                            "h264 d3d12va (direct)",
                        ),
                        (Codec::Hevc, Parsed::Hevc(info)) => (
                            Session::open_on_device_hevc(device, &info.params),
                            "hevc d3d12va (direct)",
                        ),
                        (Codec::Av1, Parsed::Av1(info)) => (
                            Session::open_on_device_av1(device, &info.params),
                            "av1 d3d12va (direct)",
                        ),
                        _ => return Err("native D3D12VA parsed codec mismatch".to_owned()),
                    };
                    let session = session
                        .map_err(|error| format!("native D3D12VA session refused: {error}"))?;
                    eprintln!("nightjar: video decoder {label}");
                    *lock(&self.shared.decoder_name) = label.to_owned();
                    if self.stall_since_us.is_none() {
                        self.stall_since_us = Some(started);
                    }
                    self.session = Some(session);
                }

                // `Ok(None)` is HEVC/AV1 not-for-output: decoded as a reference, marked
                // not-for-output (HEVC) or hidden (AV1) by the bitstream (see the
                // `Ok(None)` arm below).
                let session = self.session.as_mut().expect("opened above");
                let was_poisoned = session.is_poisoned();
                let shared = &self.shared;
                let mut attempted = decode_d3d12_picture(session, frame.data(), parsed);
                while matches!(attempted, Err(DecodeFail::Full)) {
                    if !shared.evict_oldest() {
                        break;
                    }
                    session.restore_poison(was_poisoned);
                    attempted = decode_d3d12_picture(session, frame.data(), parsed);
                }
                match attempted {
                    Ok(Some(lease)) => {
                        submitted_any = true;
                        // Queue this shown picture now (a multi-picture AU may
                        // queue several, each with its own shape/meta; the
                        // session returns `Some` only for shown pictures).
                        // `decoded` + stall-clear stay at the entry poll's GPU
                        // confirmation (above); presented-picture accounting
                        // (decode window, queueing) stays at submit, as the
                        // presenter waits the lease fence itself.
                        let ready = session::now_us();
                        let fps_millihz = self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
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
                        let pts = (i64::from(frame.number) << 32) | i64::from(frame.rtp_timestamp);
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
                        let meta = D3d12Meta {
                            width,
                            height,
                            coded_width,
                            coded_height,
                            ten_bit,
                            format_name: d3d12_meta_format_name(chroma444, ten_bit),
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
                            // The picture's parsed VUI transfer when the
                            // bitstream describes colour (18 for HLG, drawn as
                            // HLG by the presenter); unspecified reads through
                            // the presenter as before.
                            color_trc: meta_color_trc(transfer),
                            centred_chroma: false,
                            hdr10_plus_peak: sei.hdr10_plus_peak,
                            dolby_vision: sei.dolby_vision,
                        };
                        self.shared.queue(Decoded {
                            picture: Picture::D3d12Video { lease, meta },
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
                    Ok(None) => {
                        // HEVC/AV1 decoded-but-not-for-output (an AV1 hidden
                        // frame): submitted as a reference, but nothing is queued
                        // or leased for presentation and no IDR is asked. The
                        // shared `decoded` counter and the stall clock advance
                        // only when the GPU confirms this submit (next frame's
                        // entry poll), never on submit return; the pacing window
                        // samples only presented pictures, so it is untouched.
                        // The AU's remaining pictures (if any) still decode.
                        submitted_any = true;
                    }
                    Err(DecodeFail::Full) => {
                        // Every output resource stayed leased even after draining queued
                        // backlog: drop this AU (counted), leave session poisoned until an
                        // IDR arrives, arm the 1.5 s silent-stall clock, and request an IDR
                        // so subsequent predicted frames wait for recovery instead of
                        // crashing into sticky FFmpeg fallback.
                        self.awaiting_idr = true;
                        self.stall_since_us = arm_stall(self.stall_since_us, started);
                        self.shared
                            .counters
                            .replaced
                            .fetch_add(1, Ordering::Relaxed);
                        if !self.said_full {
                            self.said_full = true;
                            eprintln!(
                                "nightjar: native D3D12VA: output ring full after eviction, dropping frame and requesting IDR"
                            );
                        }
                        return Ok(DecodeStatus::NeedIdr);
                    }
                    Err(DecodeFail::NeedIdr) => {
                        if !rebuilt
                            && !submitted_any
                            && parsed_is_keyframe(parsed, frame.frame_type)
                        {
                            eprintln!(
                                "nightjar: native D3D12VA recovery keyframe refused by poisoned session; rebuilding session once"
                            );
                            self.reset_for_rebuild();
                            rebuilt = true;
                            continue 'attempt;
                        }
                        self.awaiting_idr = true;
                        self.stall_since_us = arm_stall(self.stall_since_us, started);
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
                                "nightjar: native D3D12VA parameter change on a keyframe ({message}); rebuilding the session and retrying this access unit once"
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
                        if (self.awaiting_idr || was_poisoned)
                            && !rebuilt
                            && !submitted_any
                            && parsed_is_keyframe(parsed, frame.frame_type)
                        {
                            eprintln!(
                                "nightjar: native D3D12VA stale DPB on recovery keyframe ({message}); rebuilding session once"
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

/// Whether a `D3d12DecodeError` is one of the three session identity refusals:
/// the H.264 `SessionSizing::check` (codec/depth/chroma/coded size/refs differ
/// from open), the HEVC params-identity check, or the AV1 sequence-identity
/// check — all raised as the typed [`D3d12DecodeError::ParameterChange`], as
/// opposed to the many other `BadParams` (field pictures, picture derivations,
/// wrong-session submissions) a fresh session would refuse again.
fn rebuild_kind(error: &D3d12DecodeError) -> super::RebuildKind {
    match error {
        D3d12DecodeError::ParameterChange(_) => super::RebuildKind::ParameterChange,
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

/// A decode attempt's failure, normalized so the submit tail (eviction/IDR recovery
/// vs sticky fallback) is one path.
#[derive(Debug)]
enum DecodeFail {
    /// Every output resource is shown already: evict queued backlog or drop & ask IDR.
    Full,
    /// Session is waiting on an IDR (e.g., poisoned after an unrecoverable drop): skip cleanly.
    NeedIdr,
    /// The session refused because the parameter identity changed under it
    /// (see `rebuild_kind`): on a keyframe the submit retries this AU once on
    /// a rebuilt session, otherwise it is the sticky fallback.
    ParameterChange(String),
    /// A reference/DPB refusal (`MissingReference`, `ReferenceEvicted`): fatal
    /// normally, or triggers one session rebuild on a recovery keyframe.
    StaleDpb(String),
    Fatal(String),
}

fn map_d3d12_error(error: D3d12DecodeError) -> DecodeFail {
    match error {
        D3d12DecodeError::PipelineFull => DecodeFail::Full,
        D3d12DecodeError::Poisoned => DecodeFail::NeedIdr,
        error if rebuild_kind(&error) == super::RebuildKind::ParameterChange => {
            DecodeFail::ParameterChange(format!("native D3D12VA decode failed: {error}"))
        }
        error @ (D3d12DecodeError::MissingReference | D3d12DecodeError::ReferenceEvicted) => {
            DecodeFail::StaleDpb(format!("native D3D12VA decode failed: {error}"))
        }
        other => DecodeFail::Fatal(format!("native D3D12VA decode failed: {other}")),
    }
}

fn decode_d3d12_picture(
    session: &mut Session,
    au: &[u8],
    parsed: &Parsed,
) -> Result<Option<OutputLease>, DecodeFail> {
    match parsed {
        Parsed::H264(info) => session
            .decode_picture_h264(au, info)
            .map(Some)
            .map_err(map_d3d12_error),
        Parsed::Hevc(info) => session
            .decode_picture_hevc(au, info)
            .map_err(map_d3d12_error),
        Parsed::Av1(info) => session
            .decode_picture_av1(au, info)
            .map_err(map_d3d12_error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rung_gate_needs_every_condition() {
        // (env, codec, ten_bit, chroma444, packing, refused, presenter_ready)
        let base = (true, Codec::H264, false, false, 0u8, false, true);
        assert!(
            rung_eligible(base.0, base.1, base.2, base.3, base.4, base.5, base.6),
            "all conditions met opens the rung"
        );
        assert!(
            !rung_eligible(false, base.1, base.2, base.3, base.4, base.5, base.6),
            "env off"
        );
        for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
            assert!(
                rung_eligible(base.0, codec, base.2, base.3, base.4, base.5, base.6),
                "{codec:?} 8-bit opens the rung"
            );
        }
        // 10-bit: HEVC/AV1 open (P010 presented); H.264 refuses (8-bit only).
        for codec in [Codec::Hevc, Codec::Av1] {
            assert!(
                rung_eligible(base.0, codec, true, base.3, base.4, base.5, base.6),
                "{codec:?} 10-bit opens the rung (P010)"
            );
        }
        assert!(
            !rung_eligible(true, Codec::H264, true, false, 0, false, true),
            "H.264 10-bit stays refused (8-bit only, never downconverted)"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, true, base.4, base.5, base.6),
            "unpacked planar 4:4:4 (no surface format)"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, 1, base.5, base.6),
            "packed without 4:4:4"
        );
        // Packed 4:4:4: HEVC/AV1 at 8 bits (AYUV) and 10 bits (Y410) open; H.264
        // 4:4:4 stays refused (no packed H.264 profile in scope), and unpacked
        // planar 4:4:4 or any other packing value stays refused for every codec.
        for codec in [Codec::Hevc, Codec::Av1] {
            assert!(
                rung_eligible(true, codec, false, true, 1, false, true),
                "{codec:?} packed 4:4:4 8-bit opens the rung (AYUV)"
            );
            assert!(
                rung_eligible(true, codec, true, true, 1, false, true),
                "{codec:?} packed 4:4:4 10-bit opens the rung (Y410)"
            );
            assert!(
                !rung_eligible(true, codec, false, true, 0, false, true),
                "{codec:?} unpacked planar 4:4:4 stays refused"
            );
            assert!(
                !rung_eligible(true, codec, false, true, 2, false, true),
                "{codec:?} packing 2 stays refused"
            );
        }
        assert!(
            !rung_eligible(true, Codec::H264, false, true, 1, false, true),
            "H.264 packed 4:4:4 stays refused"
        );
        assert!(
            !rung_eligible(true, Codec::H264, true, true, 1, false, true),
            "H.264 packed 4:4:4 10-bit stays refused"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, true, base.6),
            "refused this stream"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, base.5, false),
            "presenter cannot show its pictures yet"
        );
    }

    #[test]
    fn meta_format_name_names_the_leased_format_by_chroma_and_depth() {
        assert_eq!(d3d12_meta_format_name(false, false), "nv12");
        assert_eq!(d3d12_meta_format_name(false, true), "p010");
        assert_eq!(d3d12_meta_format_name(true, false), "ayuv");
        assert_eq!(d3d12_meta_format_name(true, true), "y410");
    }

    #[test]
    fn presenter_wiring_gates_the_rung_on_its_lease_contract() {
        // Pin the presenter entry itself (via the `VideoTexture` type path: the
        // `upload` module is private to `present`, the method is `pub(crate)`), so
        // deleting `upload_d3d12` fails to compile here; also pin the lease contract
        // the presenter waits on, plus the wiring flag actually gating the rung.
        let _upload_entry = crate::stream::present::VideoTexture::upload_d3d12;
        let _lease_wait = crate::native_decode::d3d12_decode::OutputLease::wait;
        let _lease_format = crate::native_decode::d3d12_decode::OutputLease::format;
        assert!(
            d3d12_presenter_wired(),
            "this module compiles only where upload_d3d12 exists (Windows)"
        );
        assert!(
            rung_eligible(
                true,
                Codec::H264,
                false,
                false,
                0,
                false,
                d3d12_presenter_wired()
            ),
            "a wired presenter opens the rung (a D3D11 device is required at the call site)"
        );
        assert!(
            !rung_eligible(true, Codec::H264, false, false, 0, false, false),
            "an unwired presenter refuses the rung"
        );
    }

    #[test]
    fn stall_bound_is_the_shared_one_and_a_half_seconds() {
        assert_eq!(SILENT_STALL_US, 1_500_000);
    }

    #[test]
    fn meta_color_trc_carries_the_parsed_transfer_including_hlg() {
        // HLG is accepted on this rung and carried as 18 so the presenter's
        // HLG draw on the copied texture fires; PQ/SDR keep their values and
        // an undescribed transfer reads as 0, exactly as before.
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
    fn stall_clears_on_gpu_confirmation_not_on_submit() {
        // Async regression: a submit acknowledging must not advance the
        // shared counter or clear the stall clock — only the session's
        // confirmed count moving does (simulated at the pure-delta level the
        // entry poll applies).
        let mut applied = 0u64;
        let mut stall = arm_stall(None, 100);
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
        let delta = confirmed_delta(applied, 2);
        assert_eq!(delta, 2, "both confirmations sync into the shared counter");
        applied += delta;
        if delta > 0 {
            stall = None;
        }
        assert_eq!(stall, None, "confirmation clears the stall clock");
        assert_eq!(confirmed_delta(applied, 1), 0, "no underflow on restart");
    }

    #[test]
    fn param_change_classifier_matches_only_the_session_identity_refusals() {
        // The typed ParameterChange variant of the three identity checks
        // (SessionSizing::check for H.264, the params-identity checks for
        // HEVC/AV1 in d3d12_decode) classifies as ParameterChange; the same
        // wording carried by BadParams, every other BadParams, and every
        // non-BadParams variant stays Other, so a malformed picture can never
        // trigger a rebuild and classification never depends on the message.
        use super::super::RebuildKind;
        for why in [
            "sizing changed",
            "HEVC params changed",
            "AV1 sequence changed",
        ] {
            assert_eq!(
                rebuild_kind(&D3d12DecodeError::ParameterChange(why)),
                RebuildKind::ParameterChange,
                "identity refusal: {why}"
            );
            assert_eq!(
                rebuild_kind(&D3d12DecodeError::BadParams(why)),
                RebuildKind::Other,
                "BadParams wording must not classify: {why}"
            );
        }
        for error in [
            D3d12DecodeError::BadParams("H.264 session parameters are missing"),
            D3d12DecodeError::BadParams("picture carries no H.264 session parameters"),
            D3d12DecodeError::BadParams("field pictures are not supported in Phase 3"),
            D3d12DecodeError::BadParams("HEVC picture submitted to a non-HEVC session"),
            D3d12DecodeError::BadParams("AV1 picture submitted to a non-AV1 session"),
            D3d12DecodeError::BadParams("AV1 film grain cb_offset exceeds the DXVA i16 field"),
            D3d12DecodeError::PipelineFull,
            D3d12DecodeError::Poisoned,
            D3d12DecodeError::Timeout,
            D3d12DecodeError::Overflow,
        ] {
            assert_eq!(
                rebuild_kind(&error),
                RebuildKind::Other,
                "non-identity refusal: {error:?}"
            );
        }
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
        let inter = av1_parser
            .parse_access_unit(&av1[1])
            .expect("second AV1 AU parses");
        assert!(
            !parsed_is_keyframe(&Parsed::Av1(Box::new(inter)), FrameType::P),
            "an AV1 inter frame is no keyframe (host marking still counts above)"
        );
    }

    #[test]
    fn a_picture_less_submit_arms_the_stall_clock_once() {
        // A PipelineFull drop (or any no-picture submit) arms the clock at its start;
        // a second drop must not restart it, or a wedged presenter would defer the
        // 1.5 s FFmpeg fallback indefinitely.
        assert_eq!(arm_stall(None, 1_000), Some(1_000));
        assert_eq!(
            arm_stall(Some(1_000), 2_500),
            Some(1_000),
            "already armed: keep"
        );
        assert_eq!(arm_stall(Some(1_000), 9_999), Some(1_000));
    }

    #[test]
    fn poisoned_and_full_errors_recover_with_idr_instead_of_fatal_fallback() {
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::PipelineFull),
            DecodeFail::Full
        ));
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::Poisoned),
            DecodeFail::NeedIdr
        ));
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::MissingReference),
            DecodeFail::StaleDpb(_)
        ));
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::ReferenceEvicted),
            DecodeFail::StaleDpb(_)
        ));
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::ParameterChange("sizing changed")),
            DecodeFail::ParameterChange(_)
        ));
        assert!(matches!(
            map_d3d12_error(D3d12DecodeError::Timeout),
            DecodeFail::Fatal(_)
        ));
    }
}
