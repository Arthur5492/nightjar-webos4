//! Shared bitstream-parser, stall-clock, colour-metadata, and rebuild helpers for the
//! native/direct video decoder pipeline drivers (`vk_direct`, `d3d12_direct`, `vaapi_direct`,
//! `v4l2_direct`, and `macos_vt_direct`).

use std::sync::atomic::Ordering;

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
use nightjar_core::sdp::{COLOR_RANGE_FULL, COLORSPACE_REC_601, COLORSPACE_REC_2020};
use nightjar_core::session::{DecodeStatus, VideoSetup};
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
use nightjar_core::video::FrameType;

use super::{Shared, lock};
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
use crate::native_decode::{
    Av1FrameType, Av1Parser, Av1PictureInfo, HevcPictureInfo, ParseError, PictureInfo, SeiMetadata,
};
use crate::native_decode::{Codec, HevcParser, Parser};

/// Maximum time without any decoded output while frames are being submitted before declaring
/// a native or direct decoder session stalled and falling back to FFmpeg.
pub(super) const SILENT_STALL_US: u64 = 1_500_000;

/// Arms the silent-stall clock unless it is already armed: the first submit that cannot
/// produce output starts the 1.5 s bound, later ones do not restart it.
pub(super) fn arm_stall(since: Option<u64>, started_us: u64) -> Option<u64> {
    since.or(Some(started_us))
}

/// In-place variant of [`arm_stall`]: sets `stall_since_us` to `Some(started_us)` only when
/// it is not already running.
pub(super) fn arm_stall_since(stall_since_us: &mut Option<u64>, started_us: u64) {
    *stall_since_us = arm_stall(*stall_since_us, started_us);
}

/// Returns `Err` when the stall clock has been armed for at least [`SILENT_STALL_US`].
pub(super) fn check_stall(
    stall_since_us: Option<u64>,
    now_us: u64,
    label: &str,
) -> Result<(), String> {
    if let Some(since) = stall_since_us
        && now_us.saturating_sub(since) >= SILENT_STALL_US
    {
        return Err(format!("{label} produced no decoded frames within 1.5 s"));
    }
    Ok(())
}

/// Clears `stall_since_us` only when a frame actually reached the decoded counter; dropped
/// or failed frames leave `last_decoded_count` unchanged so the stall deadline stays armed.
#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos"
))]
pub(super) fn note_decoded_progress(
    last_decoded_count: &mut u64,
    stall_since_us: &mut Option<u64>,
    decoded_now: u64,
) {
    if decoded_now != *last_decoded_count {
        *last_decoded_count = decoded_now;
        *stall_since_us = None;
    }
}

/// Newly GPU-confirmed decodes since `applied` was last synced into the shared counter:
/// saturating, so a restarted session's smaller count applies nothing rather than underflowing.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn confirmed_delta(applied: u64, confirmed: u64) -> u64 {
    confirmed.saturating_sub(applied)
}

/// Records one presented picture's timing sample into `shared.decode_window`.
pub(super) fn record_decode_window(shared: &Shared, enqueue_us: u64, input_us: u64, ready_us: u64) {
    let fps_millihz = shared.fps_millihz.load(Ordering::Relaxed).max(1);
    let mut timing = lock(&shared.decode_window);
    if timing.samples == 0 {
        timing.first_us = ready_us;
    }
    timing.last_us = ready_us;
    timing.samples += 1;
    timing.decoder_queue_us += input_us.saturating_sub(enqueue_us);
    let budget_us = 2_000_000_000 / u64::from(fps_millihz);
    timing.late += u32::from(ready_us.saturating_sub(enqueue_us) >= budget_us);
}

/// Packs frame number and RTP timestamp into the 64-bit presentation timestamp carried in
/// picture metadata.
pub(super) fn frame_pts(number: u32, rtp_timestamp: u32) -> i64 {
    (i64::from(number) << 32) | i64::from(rtp_timestamp)
}

/// Returns the visible crop rectangle when display dimensions are smaller than coded dimensions.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn visible_crop(
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
) -> Option<(i32, i32)> {
    (width < coded_width || height < coded_height).then_some((width.max(0), height.max(0)))
}

/// Maps `VideoSetup::color_space` to the FFmpeg/CICP matrix code stored in native picture metadata.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
fn meta_color_space(setup: &VideoSetup) -> i32 {
    match setup.color_space {
        COLORSPACE_REC_601 => 5,
        COLORSPACE_REC_2020 => 9,
        _ => 1,
    }
}

/// Maps `VideoSetup::color_range` to the FFmpeg range code stored in native picture metadata.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
fn meta_color_range(setup: &VideoSetup) -> i32 {
    if setup.color_range == COLOR_RANGE_FULL {
        2
    } else {
        1
    }
}

/// Resolves the FFmpeg/CICP matrix code for a native decoded picture, preferring the bitstream's
/// signalled VUI/sequence matrix coefficients when present and specified, and falling back to
/// `setup.color_space` otherwise.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn meta_color_space_for(setup: &VideoSetup, parsed: &Parsed) -> i32 {
    parsed_color_space(parsed).unwrap_or_else(|| meta_color_space(setup))
}

/// Resolves the FFmpeg range code (`1` limited, `2` full) for a native decoded picture, preferring
/// the bitstream's signalled VUI/sequence range flag when present and falling back to
/// `setup.color_range` otherwise.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn meta_color_range_for(setup: &VideoSetup, parsed: &Parsed) -> i32 {
    parsed_color_range(parsed).unwrap_or_else(|| meta_color_range(setup))
}

/// The `color_trc` a native picture's metadata carries for its parsed VUI/sequence transfer:
/// the signalled CICP value (18 for HLG, 16 for PQ, etc.) or 0 (unspecified) when absent.
#[cfg_attr(
    any(target_os = "macos", target_os = "ios", target_os = "tvos"),
    allow(dead_code)
)]
pub(super) fn meta_color_trc(transfer: Option<u32>) -> i32 {
    transfer.map_or(0, |t| t as i32)
}

/// The stream's codec as the native parsers see it (the FFmpeg ladder's `codec_of`).
#[cfg_attr(
    any(target_os = "macos", target_os = "ios", target_os = "tvos"),
    allow(dead_code)
)]
pub(super) fn native_codec_of(setup: &VideoSetup) -> Codec {
    match super::ffmpeg::codec_of(setup) {
        crate::media::Codec::H264 => Codec::H264,
        crate::media::Codec::Hevc => Codec::Hevc,
        crate::media::Codec::Av1 => Codec::Av1,
    }
}

/// Human-readable codec label for native-rung parse/decode diagnostics.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn codec_label(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "H.264",
        Codec::Hevc => "HEVC",
        Codec::Av1 => "AV1",
    }
}

/// The Phase 1 H.264 parser behind a sole-owner move: its cros-codecs SPS/PPS cache is `Rc`,
/// so the parser itself is not `Send`, but it is only ever touched through `&mut` by the one
/// decoder thread that owns it — moving the whole value transfers that sole ownership.
#[cfg_attr(
    any(target_os = "macos", target_os = "ios", target_os = "tvos"),
    allow(dead_code)
)]
struct SendParser(Parser);

// SAFETY: see the type doc; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendParser {}

/// The Phase 1 HEVC parser behind the same sole-owner move.
#[cfg_attr(
    any(target_os = "macos", target_os = "ios", target_os = "tvos"),
    allow(dead_code)
)]
struct SendHevcParser(HevcParser);

// SAFETY: see `SendParser`; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendHevcParser {}

/// The Phase 1 AV1 parser behind the same sole-owner move.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
struct SendAv1Parser(Av1Parser);

// SAFETY: see `SendParser`; no `Rc` clone is ever shared across threads.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
unsafe impl Send for SendAv1Parser {}

/// One parsed access unit, codec-shaped as its parser produced it. Variants are boxed because
/// the info types are multi-kilobyte and only one codec is live per stream.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
#[derive(Clone)]
pub(super) enum Parsed {
    H264(Box<PictureInfo>),
    Hevc(Box<HevcPictureInfo>),
    Av1(Box<Av1PictureInfo>),
}

/// Sole-owner bundle of the H.264, HEVC, and AV1 Phase 1 parsers for 3-codec native rungs
/// (`vk_direct`, `d3d12_direct`).
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) struct AllCodecParsers {
    h264: SendParser,
    hevc: SendHevcParser,
    av1: SendAv1Parser,
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
impl AllCodecParsers {
    pub(super) fn new() -> Self {
        Self {
            h264: SendParser(Parser::new()),
            hevc: SendHevcParser(HevcParser::new()),
            av1: SendAv1Parser(Av1Parser::new()),
        }
    }

    pub(super) fn reset(&mut self, codec: Codec) {
        match codec {
            Codec::H264 => self.h264 = SendParser(Parser::new()),
            Codec::Hevc => self.hevc = SendHevcParser(HevcParser::new()),
            Codec::Av1 => self.av1 = SendAv1Parser(Av1Parser::new()),
        }
    }

    /// Parses one access unit into one or more codec-shaped pictures (AV1 AUs may carry
    /// multiple pictures such as a hidden reference plus a show-existing presentation).
    pub(super) fn parse_access_unit(
        &mut self,
        codec: Codec,
        data: &[u8],
    ) -> Result<Vec<Parsed>, ParseError> {
        match codec {
            Codec::H264 => self
                .h264
                .0
                .parse_access_unit(Codec::H264, data)
                .map(|info| vec![Parsed::H264(Box::new(info))]),
            Codec::Hevc => self
                .hevc
                .0
                .parse_access_unit(data)
                .map(|info| vec![Parsed::Hevc(Box::new(info))]),
            Codec::Av1 => self.av1.0.parse_access_unit_multi(data).map(|infos| {
                infos
                    .into_iter()
                    .map(|info| Parsed::Av1(Box::new(info)))
                    .collect()
            }),
        }
    }
}

/// Sole-owner bundle of the H.264 and HEVC Phase 1 parsers for 2-codec Linux DMA-BUF rungs
/// (`vaapi_direct`, `v4l2_direct`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) struct H264HevcParsers {
    h264: SendParser,
    hevc: SendHevcParser,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl H264HevcParsers {
    pub(super) fn new() -> Self {
        Self {
            h264: SendParser(Parser::new()),
            hevc: SendHevcParser(HevcParser::new()),
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn reset(&mut self, codec: Codec) {
        match codec {
            Codec::H264 => self.h264 = SendParser(Parser::new()),
            Codec::Hevc => self.hevc = SendHevcParser(HevcParser::new()),
            Codec::Av1 => {}
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn parse_access_unit(
        &mut self,
        codec: Codec,
        data: &[u8],
    ) -> Result<Parsed, ParseError> {
        match codec {
            Codec::H264 => self
                .h264
                .0
                .parse_access_unit(Codec::H264, data)
                .map(|info| Parsed::H264(Box::new(info))),
            Codec::Hevc => self
                .hevc
                .0
                .parse_access_unit(data)
                .map(|info| Parsed::Hevc(Box::new(info))),
            Codec::Av1 => Err(ParseError::UnsupportedPhase1(Codec::Av1)),
        }
    }
}

/// The parsed picture's signalled matrix coefficients (CICP), when its colour description is
/// present and specifies a matrix (excluding unspecified `2`).
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_color_space(parsed: &Parsed) -> Option<i32> {
    let matrix = match parsed {
        Parsed::H264(info) => info
            .params
            .h264
            .as_ref()
            .and_then(|h264| h264.vui.as_ref())
            .filter(|vui| vui.colour_description_present_flag)
            .map(|vui| i32::from(vui.matrix_coefficients)),
        Parsed::Hevc(info) => info
            .params
            .vui
            .as_ref()
            .filter(|vui| vui.colour_description_present_flag)
            .map(|vui| vui.matrix_coeffs as i32),
        Parsed::Av1(info) => info
            .params
            .color_description_present_flag
            .then_some(i32::from(info.params.matrix_coefficients)),
    }?;
    (matrix != 2).then_some(matrix)
}

/// The parsed picture's signalled colour range (`1` limited, `2` full), when present in the
/// bitstream: H.264/HEVC from SPS VUI `video_signal_type_present_flag`, AV1 from sequence
/// `color_config`.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_color_range(parsed: &Parsed) -> Option<i32> {
    let full = match parsed {
        Parsed::H264(info) => info
            .params
            .h264
            .as_ref()
            .and_then(|h264| h264.vui.as_ref())
            .filter(|vui| vui.video_signal_type_present_flag)
            .map(|vui| vui.video_full_range_flag)?,
        Parsed::Hevc(info) => info
            .params
            .vui
            .as_ref()
            .filter(|vui| vui.video_signal_type_present_flag)
            .map(|vui| vui.video_full_range_flag)?,
        Parsed::Av1(info) => info.params.color_range,
    };
    Some(if full { 2 } else { 1 })
}

/// The parsed picture's signalled transfer characteristics, when its colour description is
/// present: H.264/HEVC from the SPS VUI, AV1 from the sequence colour config.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_transfer_characteristics(parsed: &Parsed) -> Option<u32> {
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

/// Whether this access unit may open a fresh session: the parsed picture is an independently
/// decodable keyframe for its codec (H.264/HEVC `is_idr`, coded AV1 `KeyFrame` — never a
/// `show_existing_frame` keyframe that depends on prior DPB state), or the host signalled
/// `FrameType::Idr` on a non-show-existing picture.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_is_keyframe(parsed: &Parsed, frame_type: FrameType) -> bool {
    if let Parsed::Av1(info) = parsed
        && info.frame.show_existing_frame
    {
        return false;
    }
    frame_type == FrameType::Idr
        || match parsed {
            Parsed::H264(info) => info.is_idr,
            Parsed::Hevc(info) => info.is_idr,
            Parsed::Av1(info) => info.frame.frame_type == Av1FrameType::KeyFrame,
        }
}

/// Dynamic HDR SEI/RPU metadata carried by a parsed access unit.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_sei(parsed: &Parsed) -> SeiMetadata {
    match parsed {
        Parsed::H264(info) => info.sei,
        Parsed::Hevc(info) => info.sei,
        Parsed::Av1(info) => info.sei,
    }
}

/// Display (render/cropped) dimensions carried by a parsed picture.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_display_size(parsed: &Parsed) -> (u32, u32) {
    match parsed {
        Parsed::H264(info) => (info.params.display_width, info.params.display_height),
        Parsed::Hevc(info) => (info.params.display_width, info.params.display_height),
        Parsed::Av1(info) => (info.frame.render_width, info.frame.render_height),
    }
}

/// Coded dimensions carried by a parsed picture.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn parsed_coded_size(parsed: &Parsed) -> (u32, u32) {
    match parsed {
        Parsed::H264(info) => (info.params.coded_width, info.params.coded_height),
        Parsed::Hevc(info) => (info.params.coded_width, info.params.coded_height),
        Parsed::Av1(info) => (info.frame.frame_width, info.frame.frame_height),
    }
}

/// Whether a parsed H.264/HEVC access unit is 8-bit 4:2:0 (the only format Linux's NV12
/// DMA-BUF native rungs admit this wave).
#[cfg(target_os = "linux")]
pub(super) fn is_eight_bit_420_h264_hevc(parsed: &Parsed) -> bool {
    match parsed {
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
        Parsed::Av1(_) => false,
    }
}

/// Shared tail of an in-rung session rebuild: clears the stall clock and one-shot full-ring
/// log flag, counts the rebuild, and advances the global decoder generation.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "tvos")))]
pub(super) fn finish_rebuild(
    stall_since_us: &mut Option<u64>,
    said_full: &mut bool,
    rebuilds: &mut u64,
) {
    *stall_since_us = None;
    *said_full = false;
    *rebuilds = rebuilds.saturating_add(1);
    super::bump_decoder_generation();
}

/// Whether dropping an access unit after `PipelineFull` requires requesting an IDR frame
/// versus proceeding normally when a retry succeeded.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn pipeline_full_status(succeeded_on_retry: bool) -> DecodeStatus {
    if succeeded_on_retry {
        DecodeStatus::Ok
    } else {
        DecodeStatus::NeedIdr
    }
}

/// Shared pure rung gate for the Linux DMA-BUF native rungs (`vaapi_direct` and `v4l2_direct`):
/// native decoders on, 8-bit unpacked 4:2:0 H.264 or HEVC, not refused this stream, DMA-BUF
/// presenter ready, probed device node available, and `Hardware::Auto` selected.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn dmabuf_rung_eligible(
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

#[cfg(all(test, not(any(target_os = "macos", target_os = "ios", target_os = "tvos"))))]
mod tests {
    use super::*;
    use nightjar_core::sdp::{COLOR_RANGE_LIMITED, COLORSPACE_REC_709};

    #[test]
    fn native_meta_prefers_bitstream_vui_range_and_matrix_and_falls_back_to_setup() {
        let samples = crate::mp4::read(crate::latency_bench::AV1_CLIP)
            .expect("bundled AV1 clip")
            .samples;
        let mut parser = Av1Parser::new();
        let mut info = parser
            .parse_access_unit(&samples[0])
            .expect("first AV1 AU parses");

        let make_setup = |color_space: i32, color_range: i32| VideoSetup {
            format: nightjar_core::sdp::VIDEO_FORMAT_AV1_MAIN8,
            width: 1920,
            height: 1080,
            fps: 60,
            chroma_packing: 0,
            logical_width: 1920,
            logical_height: 1080,
            color_space,
            color_range,
        };
        let setup_full_601 = make_setup(COLORSPACE_REC_601, COLOR_RANGE_FULL);
        // Explicit AV1 bitstream signalling (limited range, BT.709) overrides requested setup.
        info.params.color_range = false;
        info.params.color_description_present_flag = true;
        info.params.matrix_coefficients = 1;
        let parsed = Parsed::Av1(Box::new(info.clone()));
        assert_eq!(meta_color_range_for(&setup_full_601, &parsed), 1);
        assert_eq!(meta_color_space_for(&setup_full_601, &parsed), 1);

        // Full-range BT.2020 in bitstream overrides limited BT.709 setup.
        let setup_limited_709 = make_setup(COLORSPACE_REC_709, COLOR_RANGE_LIMITED);
        info.params.color_range = true;
        info.params.matrix_coefficients = 9;
        let parsed_bt2020 = Parsed::Av1(Box::new(info.clone()));
        assert_eq!(meta_color_range_for(&setup_limited_709, &parsed_bt2020), 2);
        assert_eq!(meta_color_space_for(&setup_limited_709, &parsed_bt2020), 9);

        // Explicit identity matrix (CICP 0) is preserved rather than treated as unspecified.
        info.params.matrix_coefficients = 0;
        let parsed_identity = Parsed::Av1(Box::new(info.clone()));
        assert_eq!(meta_color_space_for(&setup_full_601, &parsed_identity), 0);

        // Unspecified matrix (CICP 2) falls back to setup.color_space.
        info.params.matrix_coefficients = 2;
        let parsed_unspec = Parsed::Av1(Box::new(info));
        assert_eq!(meta_color_space_for(&setup_full_601, &parsed_unspec), 5);

        // H.264: absent VUI falls back to setup; range-only VUI uses VUI range + setup matrix.
        let h264_samples = crate::mp4::read(crate::latency_bench::H264_CLIP)
            .expect("bundled H.264 clip")
            .samples;
        let mut h264_parser = Parser::new();
        let mut h264_info = h264_parser
            .parse_access_unit(Codec::H264, &h264_samples[0])
            .expect("first H.264 AU parses");
        if let Some(h264) = h264_info.params.h264.as_mut() {
            h264.vui = None;
        }
        let parsed_no_vui = Parsed::H264(Box::new(h264_info.clone()));
        assert_eq!(meta_color_range_for(&setup_full_601, &parsed_no_vui), 2);
        assert_eq!(meta_color_space_for(&setup_full_601, &parsed_no_vui), 5);

        if let Some(h264) = h264_info.params.h264.as_mut() {
            h264.vui = Some(crate::native_decode::H264VuiParams {
                aspect_ratio_info_present_flag: false,
                aspect_ratio_idc: 0,
                sar_width: 0,
                sar_height: 0,
                overscan_info_present_flag: false,
                overscan_appropriate_flag: false,
                video_signal_type_present_flag: true,
                video_format: 5,
                video_full_range_flag: false,
                colour_description_present_flag: false,
                colour_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                chroma_loc_info_present_flag: false,
                chroma_sample_loc_type_top_field: 0,
                chroma_sample_loc_type_bottom_field: 0,
                timing_info_present_flag: false,
                num_units_in_tick: 0,
                time_scale: 0,
                fixed_frame_rate_flag: false,
                nal_hrd_parameters_present_flag: false,
                vcl_hrd_parameters_present_flag: false,
                low_delay_hrd_flag: false,
                pic_struct_present_flag: false,
                bitstream_restriction_flag: false,
                motion_vectors_over_pic_boundaries_flag: false,
                max_bytes_per_pic_denom: 0,
                max_bits_per_mb_denom: 0,
                log2_max_mv_length_horizontal: 0,
                log2_max_mv_length_vertical: 0,
                max_num_reorder_frames: 0,
                max_dec_frame_buffering: 0,
            });
        }
        let parsed_range_only = Parsed::H264(Box::new(h264_info));
        assert_eq!(meta_color_range_for(&setup_full_601, &parsed_range_only), 1);
        assert_eq!(meta_color_space_for(&setup_full_601, &parsed_range_only), 5);
    }
}
