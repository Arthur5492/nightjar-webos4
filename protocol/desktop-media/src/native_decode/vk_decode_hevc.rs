//! Phase 2 HEVC of the native FFmpeg-free desktop decoders: a standalone native HEVC
//! Vulkan Video decode session (`VK_KHR_video_decode_queue` + `VK_KHR_video_decode_h265`)
//! fed by Phase 1's `hevc::HevcParser` (`HevcPictureInfo`) and a POC-keyed slot table
//! local to this module (the Phase 1 `dpb` is `frame_num`-keyed for H.264; HEVC has no
//! frame numbers, so references resolve by full POC). It mirrors `vk_decode`'s H.264
//! session shape — probe, DPB/output pools, distinct-output leasing, timeline submits —
//! and hands out the same `vk_decode::OutputLease`/`DecodedPicture` types, so the
//! presenter's in-place sampling (`Planes::sample_vk_image`, Linux) works unchanged.
//!
//! Supported subset (everything else refuses visibly, never silently): 8-bit 4:2:0
//! (the presenter samples the one two-plane `G8_B8R8_2PLANE_420_UNORM` image),
//! 10-bit 4:2:0 Main10 (the two-plane `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`
//! image, sampled as `R16`/`R16G16` planes), and 8-/10-bit 4:4:4 (the two-plane
//! `G8_B8R8_2PLANE_444_UNORM` / `G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16` images,
//! sampled as full-resolution `R8`/`R8G8` or `R16`/`R16G16` planes; the probed
//! profile carries `TYPE_444` so the caps query only answers with 4:4:4 formats,
//! and a driver offering only 3-plane 4:4:4 refuses visibly at the format pick).
//! 4:2:2, mono and other depths refuse here and at the rung, not copied. One
//! SPS/PPS/VPS set
//! per session (a parameter-set change is `ParameterChange`, as in the H.264 path), and
//! distinct output images only (coincident DPB output cannot be leased).
//!
//! Audit notes against the Phase 1 mirrors (`types.rs`) and ash 0.38's `Std*` structs:
//!
//! - There is no `StdVideoDecodeH265SliceSegmentHeader` for decode (that struct exists
//!   only for encode): the driver parses slice segment headers from the bitstream
//!   itself, given `VideoDecodeH265PictureInfoKHR`'s slice-segment offsets (4-byte
//!   Annex-B start code per slice segment, the `vk_decode` H.264 packing convention)
//!   plus `StdVideoDecodeH265PictureInfo { PicOrderCntVal, NumDeltaPocsOfRefRpsIdx,
//!   NumBitsForSTRefPicSetInSlice, RefPicSetStCurrBefore/After/LtCurr slot arrays }`.
//! - `NumBitsForSTRefPicSetInSlice` is derived here for slice-signalled
//!   short-term RPSs: a non-predicted set counts its exact `st_ref_pic_set`
//!   ue(v) bits from the resolved deltas, an inter-predicted set counts the
//!   inter-prediction bits plus one used-by-current bit per referenced
//!   position and a `use_delta_flag` bit wherever the mirrored
//!   `used_by_curr_pic_flag` is clear (the parser reconstructs both per-entry
//!   flags from cros's resolved deltas; see `hevc.rs`). A predicted set whose
//!   mirror flags are missing or inconsistent (directly-built picture info)
//!   still refuses `BadParams` rather than guessing the count.
//! - Scaling lists are handed over resolved exactly when the corresponding
//!   `*_scaling_list_data_present_flag` is set (SPS lists when the SPS signals
//!   data, PPS lists only when the PPS signals data); otherwise the pointers
//!   stay null and the driver applies the spec default matrices (for the PPS,
//!   the SPS lists), which is what an absent scaling-list set means.
//! - SPS/PPS palette predictor initializer entries are mirrored by the parser
//!   (cros exposes both arrays) and handed over in
//!   `StdVideoH265PredictorPaletteEntries` whenever the corresponding
//!   present flag is set; a stream whose entries do not fit the std `u16`
//!   entries (or the 128-entry arrays) refuses `BadParams`.
//! - The VPS profile-tier-level is mirrored independently: cros exposes and
//!   parses it, `HevcVpsParams` carries it, and the Std VPS struct points at
//!   its own owned `StdVideoH265ProfileTierLevel` (encoders usually signal the
//!   identical PTL in VPS and SPS, but nothing here assumes it — a differing
//!   VPS PTL reaches the driver as signalled). VPS timing/HRD fields are not
//!   mirrored and the timing flag stays clear with null HRD — timing/HRD
//!   never affect decoded pixels, the same driver-defaults treatment the
//!   H.264 path gives unmirrored VUI HRD sets.
//! - Short-term RPS conversion hands the driver the resolved cumulative deltas as
//!   explicit `delta_poc_s*_minus1` differences, preserving the signalled
//!   `inter_ref_pic_set_prediction_flag`, `delta_idx_minus1`, sign and
//!   `abs_delta_rps_minus1`. cros-codecs discards the per-entry
//!   `used_by_curr_pic_flag`/`use_delta_flag` bits of an inter-predicted set
//!   during parsing, so the parser reconstructs them from the resolved deltas
//!   against the referenced set (`hevc.rs`) and this conversion mirrors them
//!   into the std bitmasks over the referenced set's positions (§7.4.8), with
//!   the derived-entry `used_by_curr_pic_s*_flag` masks alongside. A predicted
//!   set whose mirror flags are missing or inconsistent (directly-built
//!   params) refuses here rather than reaching the driver in a shape it would
//!   derive differently; an explicit set carrying stray reference flags
//!   refuses likewise.
//! - `pic_output_flag` clear pictures are decoded and submitted as
//!   references exactly like presented ones, but `decode_picture` returns
//!   `Ok(None)` for them (no lease): the output slot returns to the pool
//!   after the timeline wait, the picture is counted, and the caller must
//!   not queue/present it or ask for an IDR on its account.
//!
//! The `#[ignore]` GPU test at the bottom mirrors the H.264 gate and must not be run
//! on this host either — Vulkan decode execution here is banned for this work (the
//! H.264 gate crashed the machine; see `vk_decode.rs`'s header).

use std::ffi::CStr;
use std::fmt;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use vk::native::{
    StdVideoDecodeH265PictureInfo, StdVideoDecodeH265PictureInfoFlags,
    StdVideoDecodeH265ReferenceInfo, StdVideoDecodeH265ReferenceInfoFlags,
    StdVideoH265DecPicBufMgr, StdVideoH265LongTermRefPicsSps, StdVideoH265PictureParameterSet,
    StdVideoH265PpsFlags, StdVideoH265PredictorPaletteEntries, StdVideoH265ProfileTierLevel,
    StdVideoH265ProfileTierLevelFlags, StdVideoH265ScalingLists, StdVideoH265SequenceParameterSet,
    StdVideoH265SequenceParameterSetVui, StdVideoH265ShortTermRefPicSet,
    StdVideoH265ShortTermRefPicSetFlags, StdVideoH265SpsFlags, StdVideoH265SpsVuiFlags,
    StdVideoH265VideoParameterSet, StdVideoH265VpsFlags,
};

use super::hevc::{self, long_term_lsb_lt, long_term_used};
use super::types::{
    HevcParams, HevcPictureInfo, HevcPpsRangeExtension, HevcPpsSccExtension, HevcProfileTierLevel,
    HevcScalingLists, HevcShortTermRefPicSet, HevcSpsRangeExtension, HevcSpsSccExtension,
    HevcVpsParams, HevcVuiParams,
};
use super::vk_decode::{
    BitstreamSink, DECODE_RING_DEPTH, DecodeRingSlot, DecodedPicture, DeviceGuard, DeviceOwnership,
    FreeList, MappedSlice, OpenSource, OutputLease, OutputMode, PictureSlot, Probe, RingTracker,
    SemaphoreGuard, SharedDevice, SlotPool, ValidationDiagnostic, VkDecodeError, WAIT,
    align_up_usize, annex_b_slices_len, color_range, copy_queue_family, describe_component_mapping,
    destroy_instance_with_validation, dpb_format_features_ok, find_memory_type,
    format_optimal_features, layered_dpb_required, make_bitstream_buffer, make_decode_ring,
    next_session_generation, output_format_features_ok, output_usage_with_storage,
    padded_bitstream_size, plane0_bytes_per_sample, plane0_staging_format, probe_device_general,
    probe_formats_for_profile, query_output_sharing_families, readback_post_copy_barrier,
    readback_pre_copy_barrier, vk_validation_extension_listed,
};

/// Device extensions an owned HEVC session is created with.
const EXTENSIONS_HEVC: [&CStr; 3] = [
    c"VK_KHR_video_queue",
    c"VK_KHR_video_decode_queue",
    c"VK_KHR_video_decode_h265",
];

/// Why an HEVC Vulkan Video session could not be opened or a picture could not be decoded.
/// Mirrors `vk_decode::VkDecodeError`'s shape, plus the POC table's two typed failures
/// (a used reference whose picture was never inserted, and slot exhaustion).
#[derive(Clone, Debug, PartialEq)]
pub enum VkHevcDecodeError {
    /// The loader, device, extension set or capability flags do not offer this session.
    Unsupported(String),
    /// A Vulkan call failed.
    Vulkan(vk::Result),
    /// Session parameters this phase refuses (not 8-/10-bit 4:2:0, unmirrored fields a
    /// struct needs).
    BadParams(&'static str),
    /// The picture's parameter-set fingerprint differs from the session's
    /// open-time fingerprint (a VPS/PPS/SPS redefinition): a fresh session
    /// would accept this picture. Kept distinct from [`Self::BadParams`] so the
    /// pipeline can classify a rebuild without matching on the message text;
    /// the Display text is the same refusal wording `BadParams` carried.
    ParameterChange(&'static str),
    /// Every output image is leased to a presenter-held picture: the caller drops this
    /// access unit (counted) and retries with the next one. Nothing was decoded or
    /// marked in the POC table.
    PipelineFull,
    /// The timeline semaphore did not reach the picture's value within [`WAIT`].
    Timeout,
    /// The submission fence did not signal within [`WAIT`].
    FenceTimeout,
    /// A size computation overflowed.
    Overflow,
    /// Every POC-table slot is long-term pinned: nothing may be evicted.
    DpbExhausted,
    /// A reference the slice header marks used-by-current has no slot (its picture was
    /// dropped or never decoded): the strict 0-reorder table cannot conceal it, so the
    /// caller falls back visibly instead of decoding against a missing reference.
    MissingReference(i32),
}

impl fmt::Display for VkHevcDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "unsupported: {why}"),
            Self::Vulkan(result) => write!(f, "Vulkan call failed: {result}"),
            Self::BadParams(why) | Self::ParameterChange(why) => {
                write!(f, "session parameters refused: {why}")
            }
            Self::PipelineFull => write!(f, "every output image is leased to a shown picture"),
            Self::Timeout => write!(f, "timeline semaphore wait timed out after {WAIT:?}"),
            Self::FenceTimeout => write!(f, "submission fence wait timed out after {WAIT:?}"),
            Self::Overflow => write!(f, "size computation overflowed"),
            Self::DpbExhausted => {
                write!(
                    f,
                    "HEVC POC table exhausted: all slots are long-term pinned"
                )
            }
            Self::MissingReference(poc) => {
                write!(
                    f,
                    "reference picture with POC {poc} is not in the decoded picture buffer"
                )
            }
        }
    }
}

impl std::error::Error for VkHevcDecodeError {}

impl From<vk::Result> for VkHevcDecodeError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

impl From<VkDecodeError> for VkHevcDecodeError {
    fn from(error: VkDecodeError) -> Self {
        match error {
            VkDecodeError::Unsupported(why) => Self::Unsupported(why),
            VkDecodeError::Vulkan(result) => Self::Vulkan(result),
            VkDecodeError::Parse(error) => Self::Unsupported(error.to_string()),
            VkDecodeError::Dpb(_) => Self::DpbExhausted,
            VkDecodeError::BadParams(why) => Self::BadParams(why),
            VkDecodeError::ParameterChange(why) => Self::ParameterChange(why),
            VkDecodeError::PipelineFull => Self::PipelineFull,
            VkDecodeError::Timeout => Self::Timeout,
            VkDecodeError::FenceTimeout => Self::FenceTimeout,
            VkDecodeError::Overflow => Self::Overflow,
            VkDecodeError::ReferenceEvicted => Self::Unsupported(
                "a listed reference picture was replaced by the current picture's DPB \
                 allocation"
                    .into(),
            ),
        }
    }
}

type Result<T> = std::result::Result<T, VkHevcDecodeError>;

fn bad<T>(why: &'static str) -> Result<T> {
    Err(VkHevcDecodeError::BadParams(why))
}

fn unsupported<T>(why: impl Into<String>) -> Result<T> {
    Err(VkHevcDecodeError::Unsupported(why.into()))
}

/// The session-parameter checks every open runs first: 8- or 10-bit 4:2:0 or
/// 4:4:4 at one depth for luma and chroma (the presenter samples the two-plane
/// image of that depth and chroma; 4:2:2, mono and other depths are refused,
/// never copied), no separate colour planes,
/// inter-predicted SPS short-term sets are handed over with their reconstructed
/// per-reference flags (see the module header), SPS long-term counts past the
/// std 32-entry array refuse, and a usable DPB size (the largest
/// `max_dec_pic_buffering` over the signalled sub-layers).
fn open_params(params: &HevcParams) -> Result<(vk::Extent2D, u32)> {
    let depth_ok = matches!(
        (params.bit_depth_luma_minus8, params.bit_depth_chroma_minus8),
        (0, 0) | (2, 2)
    );
    if !matches!(params.chroma_format_idc, 1 | 3) || !depth_ok {
        return bad(
            "only 8- or 10-bit 4:2:0/4:4:4 HEVC opens in the native Vulkan session \
             (one depth for luma and chroma; 4:2:2, mono and other depths are refused here)",
        );
    }
    if params.coded_width == 0 || params.coded_height == 0 {
        return bad("HEVC SPS coded size is zero");
    }
    if params.separate_colour_plane_flag {
        return bad(
            "HEVC separate_colour_plane_flag streams refuse in the native Vulkan \
             session (the session and presenter assume one two-plane image)",
        );
    }
    if params.num_long_term_ref_pics_sps > 32 {
        return bad("HEVC SPS long-term reference count exceeds the StdVideoH265 array (32)");
    }
    let sublayers = usize::from(params.max_sub_layers_minus1.min(6)) + 1;
    let needed = params.max_dec_pic_buffering_minus1[..sublayers]
        .iter()
        .map(|&value| u32::from(value) + 1)
        .max()
        .unwrap_or(1);
    Ok((
        vk::Extent2D {
            width: params.coded_width,
            height: params.coded_height,
        },
        needed,
    ))
}

/// The session `maxCodedExtent` for one probed device: the SPS coded extent
/// rounded UP to the device's `pictureAccessGranularity` (the session extent,
/// the picture-image extents and every picture-resource `codedExtent` use the
/// rounded value; the display crop is unchanged). `None` refuses the device
/// when the rounded extent falls outside probed `[min, max]`.
fn hevc_session_extent(
    coded: vk::Extent2D,
    min_coded: vk::Extent2D,
    max_coded: vk::Extent2D,
    granularity: vk::Extent2D,
) -> Option<vk::Extent2D> {
    let round_up = |value: u32, step: u32| -> Option<u32> {
        let step = step.max(1);
        value.div_ceil(step).checked_mul(step)
    };
    let width = round_up(coded.width, granularity.width)?;
    let height = round_up(coded.height, granularity.height)?;
    if width < min_coded.width
        || height < min_coded.height
        || width > max_coded.width
        || height > max_coded.height
    {
        return None;
    }
    Some(vk::Extent2D { width, height })
}

/// Whether the SPS PTL level exceeds the probed codec segment's
/// `maxLevelIdc` (a `StdVideoH265LevelIdc` ordinal). A raw level with no std
/// equivalent counts as exceeding: the std mirror would refuse it anyway.
fn sps_level_exceeds(general_level_idc: u32, codec_max_level_idc: u32) -> bool {
    std_level_idc(general_level_idc).is_none_or(|level| level > codec_max_level_idc)
}

/// Why the SPS DPB need refuses one probed device, if it does: the need
/// (largest `max_dec_pic_buffering`) must fit both the device's DPB slots —
/// under this session's 60-slot cap (see `open_inner`) — and its active
/// reference pictures. Clamping below the SPS need would silently
/// under-provision the session, so the device is skipped instead.
fn dpb_need_refusal(
    needed_dpb: u32,
    max_dpb_slots: u32,
    max_active_reference_pictures: u32,
) -> Option<&'static str> {
    if needed_dpb > max_dpb_slots.min(60) {
        return Some(
            "the SPS-signalled DPB size exceeds the device's max DPB slots \
             (or this session's 60-slot cap)",
        );
    }
    if needed_dpb > max_active_reference_pictures {
        return Some(
            "the SPS-signalled DPB size exceeds the device's max active \
             reference pictures",
        );
    }
    None
}

/// The PPS fields the std PPS froze at open (every PPS field
/// `OwnedStdHevcParams::build` reads, compared directly — no hashing).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HevcPpsFingerprint {
    dependent_slice_segments_enabled_flag: bool,
    output_flag_present_flag: bool,
    num_extra_slice_header_bits: u8,
    sign_data_hiding_enabled_flag: bool,
    cabac_init_present_flag: bool,
    num_ref_idx_l0_default_active_minus1: u8,
    num_ref_idx_l1_default_active_minus1: u8,
    init_qp_minus26: i8,
    constrained_intra_pred_flag: bool,
    transform_skip_enabled_flag: bool,
    cu_qp_delta_enabled_flag: bool,
    diff_cu_qp_delta_depth: u8,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    slice_chroma_qp_offsets_present_flag: bool,
    weighted_pred_flag: bool,
    weighted_bipred_flag: bool,
    transquant_bypass_enabled_flag: bool,
    tiles_enabled_flag: bool,
    entropy_coding_sync_enabled_flag: bool,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    uniform_spacing_flag: bool,
    column_width_minus1: Vec<u32>,
    row_height_minus1: Vec<u32>,
    loop_filter_across_tiles_enabled_flag: bool,
    loop_filter_across_slices_enabled_flag: bool,
    deblocking_filter_control_present_flag: bool,
    deblocking_filter_override_enabled_flag: bool,
    deblocking_filter_disabled_flag: bool,
    beta_offset_div2: i8,
    tc_offset_div2: i8,
    pps_scaling_list_data_present_flag: bool,
    pps_scaling_lists: HevcScalingLists,
    lists_modification_present_flag: bool,
    log2_parallel_merge_level_minus2: u8,
    slice_segment_header_extension_present_flag: bool,
    pps_extension_present_flag: bool,
    pps_range_extension: Option<HevcPpsRangeExtension>,
    pps_scc_extension_flag: bool,
    pps_scc_extension: Option<HevcPpsSccExtension>,
}

impl HevcPpsFingerprint {
    /// Compare every frozen PPS field against `params` by reference without cloning vectors or extensions.
    fn matches(&self, params: &HevcParams) -> bool {
        let Self {
            dependent_slice_segments_enabled_flag,
            output_flag_present_flag,
            num_extra_slice_header_bits,
            sign_data_hiding_enabled_flag,
            cabac_init_present_flag,
            num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1,
            init_qp_minus26,
            constrained_intra_pred_flag,
            transform_skip_enabled_flag,
            cu_qp_delta_enabled_flag,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets_present_flag,
            weighted_pred_flag,
            weighted_bipred_flag,
            transquant_bypass_enabled_flag,
            tiles_enabled_flag,
            entropy_coding_sync_enabled_flag,
            num_tile_columns_minus1,
            num_tile_rows_minus1,
            uniform_spacing_flag,
            column_width_minus1,
            row_height_minus1,
            loop_filter_across_tiles_enabled_flag,
            loop_filter_across_slices_enabled_flag,
            deblocking_filter_control_present_flag,
            deblocking_filter_override_enabled_flag,
            deblocking_filter_disabled_flag,
            beta_offset_div2,
            tc_offset_div2,
            pps_scaling_list_data_present_flag,
            pps_scaling_lists,
            lists_modification_present_flag,
            log2_parallel_merge_level_minus2,
            slice_segment_header_extension_present_flag,
            pps_extension_present_flag,
            pps_range_extension,
            pps_scc_extension_flag,
            pps_scc_extension,
        } = self;
        *dependent_slice_segments_enabled_flag == params.dependent_slice_segments_enabled_flag
            && *output_flag_present_flag == params.output_flag_present_flag
            && *num_extra_slice_header_bits == params.num_extra_slice_header_bits
            && *sign_data_hiding_enabled_flag == params.sign_data_hiding_enabled_flag
            && *cabac_init_present_flag == params.cabac_init_present_flag
            && *num_ref_idx_l0_default_active_minus1 == params.num_ref_idx_l0_default_active_minus1
            && *num_ref_idx_l1_default_active_minus1 == params.num_ref_idx_l1_default_active_minus1
            && *init_qp_minus26 == params.init_qp_minus26
            && *constrained_intra_pred_flag == params.constrained_intra_pred_flag
            && *transform_skip_enabled_flag == params.transform_skip_enabled_flag
            && *cu_qp_delta_enabled_flag == params.cu_qp_delta_enabled_flag
            && *diff_cu_qp_delta_depth == params.diff_cu_qp_delta_depth
            && *cb_qp_offset == params.cb_qp_offset
            && *cr_qp_offset == params.cr_qp_offset
            && *slice_chroma_qp_offsets_present_flag == params.slice_chroma_qp_offsets_present_flag
            && *weighted_pred_flag == params.weighted_pred_flag
            && *weighted_bipred_flag == params.weighted_bipred_flag
            && *transquant_bypass_enabled_flag == params.transquant_bypass_enabled_flag
            && *tiles_enabled_flag == params.tiles_enabled_flag
            && *entropy_coding_sync_enabled_flag == params.entropy_coding_sync_enabled_flag
            && *num_tile_columns_minus1 == params.num_tile_columns_minus1
            && *num_tile_rows_minus1 == params.num_tile_rows_minus1
            && *uniform_spacing_flag == params.uniform_spacing_flag
            && *column_width_minus1 == params.column_width_minus1
            && *row_height_minus1 == params.row_height_minus1
            && *loop_filter_across_tiles_enabled_flag
                == params.loop_filter_across_tiles_enabled_flag
            && *loop_filter_across_slices_enabled_flag
                == params.loop_filter_across_slices_enabled_flag
            && *deblocking_filter_control_present_flag
                == params.deblocking_filter_control_present_flag
            && *deblocking_filter_override_enabled_flag
                == params.deblocking_filter_override_enabled_flag
            && *deblocking_filter_disabled_flag == params.deblocking_filter_disabled_flag
            && *beta_offset_div2 == params.beta_offset_div2
            && *tc_offset_div2 == params.tc_offset_div2
            && *pps_scaling_list_data_present_flag == params.pps_scaling_list_data_present_flag
            && *pps_scaling_lists == params.pps_scaling_lists
            && *lists_modification_present_flag == params.lists_modification_present_flag
            && *log2_parallel_merge_level_minus2 == params.log2_parallel_merge_level_minus2
            && *slice_segment_header_extension_present_flag
                == params.slice_segment_header_extension_present_flag
            && *pps_extension_present_flag == params.pps_extension_present_flag
            && *pps_range_extension == params.pps_range_extension
            && *pps_scc_extension_flag == params.pps_scc_extension_flag
            && *pps_scc_extension == params.pps_scc_extension
    }
}

fn pps_fingerprint(params: &HevcParams) -> HevcPpsFingerprint {
    HevcPpsFingerprint {
        dependent_slice_segments_enabled_flag: params.dependent_slice_segments_enabled_flag,
        output_flag_present_flag: params.output_flag_present_flag,
        num_extra_slice_header_bits: params.num_extra_slice_header_bits,
        sign_data_hiding_enabled_flag: params.sign_data_hiding_enabled_flag,
        cabac_init_present_flag: params.cabac_init_present_flag,
        num_ref_idx_l0_default_active_minus1: params.num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1: params.num_ref_idx_l1_default_active_minus1,
        init_qp_minus26: params.init_qp_minus26,
        constrained_intra_pred_flag: params.constrained_intra_pred_flag,
        transform_skip_enabled_flag: params.transform_skip_enabled_flag,
        cu_qp_delta_enabled_flag: params.cu_qp_delta_enabled_flag,
        diff_cu_qp_delta_depth: params.diff_cu_qp_delta_depth,
        cb_qp_offset: params.cb_qp_offset,
        cr_qp_offset: params.cr_qp_offset,
        slice_chroma_qp_offsets_present_flag: params.slice_chroma_qp_offsets_present_flag,
        weighted_pred_flag: params.weighted_pred_flag,
        weighted_bipred_flag: params.weighted_bipred_flag,
        transquant_bypass_enabled_flag: params.transquant_bypass_enabled_flag,
        tiles_enabled_flag: params.tiles_enabled_flag,
        entropy_coding_sync_enabled_flag: params.entropy_coding_sync_enabled_flag,
        num_tile_columns_minus1: params.num_tile_columns_minus1,
        num_tile_rows_minus1: params.num_tile_rows_minus1,
        uniform_spacing_flag: params.uniform_spacing_flag,
        column_width_minus1: params.column_width_minus1.clone(),
        row_height_minus1: params.row_height_minus1.clone(),
        loop_filter_across_tiles_enabled_flag: params.loop_filter_across_tiles_enabled_flag,
        loop_filter_across_slices_enabled_flag: params.loop_filter_across_slices_enabled_flag,
        deblocking_filter_control_present_flag: params.deblocking_filter_control_present_flag,
        deblocking_filter_override_enabled_flag: params.deblocking_filter_override_enabled_flag,
        deblocking_filter_disabled_flag: params.deblocking_filter_disabled_flag,
        beta_offset_div2: params.beta_offset_div2,
        tc_offset_div2: params.tc_offset_div2,
        pps_scaling_list_data_present_flag: params.pps_scaling_list_data_present_flag,
        pps_scaling_lists: params.pps_scaling_lists.clone(),
        lists_modification_present_flag: params.lists_modification_present_flag,
        log2_parallel_merge_level_minus2: params.log2_parallel_merge_level_minus2,
        slice_segment_header_extension_present_flag: params
            .slice_segment_header_extension_present_flag,
        pps_extension_present_flag: params.pps_extension_present_flag,
        pps_range_extension: params.pps_range_extension.clone(),
        pps_scc_extension_flag: params.pps_scc_extension_flag,
        pps_scc_extension: params.pps_scc_extension.clone(),
    }
}

/// The open-time identity of one VPS/SPS/PPS combination: every
/// `HevcParams` field `OwnedStdHevcParams::build` froze into the std
/// session (ids, sizes, depths, chroma, PTLs, POC/DPB sizing scalars, the
/// SPS short-term sets as stored — predicted ones included — scaling lists,
/// long-term SPS arrays, extensions, VUI, and the PPS projection above),
/// compared directly with derived equality. Same-id redefinitions of any of
/// these must never decode against the open-time std sets while the parser
/// resolves references from new ones, so `decode_picture` compares this
/// fingerprint on every picture (the SCC extension structs carry the palette
/// predictor initializer entries, so those fingerprint with the extensions).
/// Not fingerprinted, because the mirror does not carry them: VUI HRD sets
/// (the builder clears the HRD flag, so nothing frozen depends on them).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HevcSessionFingerprint {
    vps_id: Option<u8>,
    sps_id: u8,
    pps_id: u8,
    video_parameter_set_id: u8,
    coded_width: u32,
    coded_height: u32,
    display_width: u32,
    display_height: u32,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    chroma_format_idc: u8,
    chroma_array_type: u8,
    separate_colour_plane_flag: bool,
    temporal_id_nesting_flag: bool,
    conformance_window_flag: bool,
    conf_win_left_offset: u32,
    conf_win_right_offset: u32,
    conf_win_top_offset: u32,
    conf_win_bottom_offset: u32,
    /// Full SPS PTL as mirrored: every field `to_std_ptl` writes (profile
    /// space/idc, tier, progressive/interlaced/non-packed/frame-only flags,
    /// level) — storing the whole mirror also catches sub-layer changes the
    /// std build does not freeze, which refuse visibly rather than silently.
    profile_tier_level: HevcProfileTierLevel,
    vps_profile_tier_level: Option<HevcProfileTierLevel>,
    log2_max_pic_order_cnt_lsb_minus4: u8,
    max_sub_layers_minus1: u8,
    sub_layer_ordering_info_present_flag: bool,
    max_dec_pic_buffering_minus1: [u8; 7],
    max_num_reorder_pics: [u8; 7],
    max_latency_increase_plus1: [u8; 7],
    log2_min_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_luma_coding_block_size: u8,
    log2_min_luma_transform_block_size_minus2: u8,
    log2_diff_max_min_luma_transform_block_size: u8,
    max_transform_hierarchy_depth_inter: u8,
    max_transform_hierarchy_depth_intra: u8,
    amp_enabled_flag: bool,
    sample_adaptive_offset_enabled_flag: bool,
    pcm_enabled_flag: bool,
    pcm_sample_bit_depth_luma_minus1: u8,
    pcm_sample_bit_depth_chroma_minus1: u8,
    log2_min_pcm_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pcm_loop_filter_disabled_flag: bool,
    temporal_mvp_enabled_flag: bool,
    strong_intra_smoothing_enabled_flag: bool,
    extension_present_flag: bool,
    scc_extension_flag: bool,
    range_extension: Option<HevcSpsRangeExtension>,
    scc_extension: Option<HevcSpsSccExtension>,
    vui: Option<HevcVuiParams>,
    scaling_list_enabled_flag: bool,
    scaling_list_data_present_flag: bool,
    scaling_lists: HevcScalingLists,
    num_short_term_ref_pic_sets: u8,
    short_term_ref_pic_sets: Vec<HevcShortTermRefPicSet>,
    long_term_ref_pics_present_flag: bool,
    num_long_term_ref_pics_sps: u8,
    lt_ref_pic_poc_lsb_sps: Vec<u32>,
    used_by_curr_pic_lt_sps_flag: Vec<bool>,
    pps: HevcPpsFingerprint,
}

impl HevcSessionFingerprint {
    /// Verify `params` matches the open-time fingerprint by reference without cloning parameter sets.
    fn verify(&self, params: &HevcParams) -> std::result::Result<(), &'static str> {
        let Self {
            vps_id,
            sps_id,
            pps_id,
            video_parameter_set_id,
            coded_width,
            coded_height,
            display_width,
            display_height,
            bit_depth_luma_minus8,
            bit_depth_chroma_minus8,
            chroma_format_idc,
            chroma_array_type,
            separate_colour_plane_flag,
            temporal_id_nesting_flag,
            conformance_window_flag,
            conf_win_left_offset,
            conf_win_right_offset,
            conf_win_top_offset,
            conf_win_bottom_offset,
            profile_tier_level,
            vps_profile_tier_level,
            log2_max_pic_order_cnt_lsb_minus4,
            max_sub_layers_minus1,
            sub_layer_ordering_info_present_flag,
            max_dec_pic_buffering_minus1,
            max_num_reorder_pics,
            max_latency_increase_plus1,
            log2_min_luma_coding_block_size_minus3,
            log2_diff_max_min_luma_coding_block_size,
            log2_min_luma_transform_block_size_minus2,
            log2_diff_max_min_luma_transform_block_size,
            max_transform_hierarchy_depth_inter,
            max_transform_hierarchy_depth_intra,
            amp_enabled_flag,
            sample_adaptive_offset_enabled_flag,
            pcm_enabled_flag,
            pcm_sample_bit_depth_luma_minus1,
            pcm_sample_bit_depth_chroma_minus1,
            log2_min_pcm_luma_coding_block_size_minus3,
            log2_diff_max_min_pcm_luma_coding_block_size,
            pcm_loop_filter_disabled_flag,
            temporal_mvp_enabled_flag,
            strong_intra_smoothing_enabled_flag,
            extension_present_flag,
            scc_extension_flag,
            range_extension,
            scc_extension,
            vui,
            scaling_list_enabled_flag,
            scaling_list_data_present_flag,
            scaling_lists,
            num_short_term_ref_pic_sets,
            short_term_ref_pic_sets,
            long_term_ref_pics_present_flag,
            num_long_term_ref_pics_sps,
            lt_ref_pic_poc_lsb_sps,
            used_by_curr_pic_lt_sps_flag,
            pps,
        } = self;
        let param_vps_id = params.vps.as_ref().map(|vps| vps.video_parameter_set_id);
        let param_vps_ptl = params.vps.as_ref().map(|vps| &vps.profile_tier_level);
        if *vps_id != param_vps_id || vps_profile_tier_level.as_ref() != param_vps_ptl {
            return Err("VPS parameter-set redefinition needs a new video session \
                 (the VPS frozen into this session differs)");
        }
        if *pps_id != params.pps_id || !pps.matches(params) {
            return Err("PPS parameter-set redefinition needs a new video session \
                 (the PPS frozen into this session differs)");
        }
        let sps_matches = *sps_id == params.sps_id
            && *video_parameter_set_id == params.video_parameter_set_id
            && *coded_width == params.coded_width
            && *coded_height == params.coded_height
            && *display_width == params.display_width
            && *display_height == params.display_height
            && *bit_depth_luma_minus8 == params.bit_depth_luma_minus8
            && *bit_depth_chroma_minus8 == params.bit_depth_chroma_minus8
            && *chroma_format_idc == params.chroma_format_idc
            && *chroma_array_type == params.chroma_array_type
            && *separate_colour_plane_flag == params.separate_colour_plane_flag
            && *temporal_id_nesting_flag == params.temporal_id_nesting_flag
            && *conformance_window_flag == params.conformance_window_flag
            && *conf_win_left_offset == params.conf_win_left_offset
            && *conf_win_right_offset == params.conf_win_right_offset
            && *conf_win_top_offset == params.conf_win_top_offset
            && *conf_win_bottom_offset == params.conf_win_bottom_offset
            && *profile_tier_level == params.profile_tier_level
            && *log2_max_pic_order_cnt_lsb_minus4 == params.log2_max_pic_order_cnt_lsb_minus4
            && *max_sub_layers_minus1 == params.max_sub_layers_minus1
            && *sub_layer_ordering_info_present_flag == params.sub_layer_ordering_info_present_flag
            && *max_dec_pic_buffering_minus1 == params.max_dec_pic_buffering_minus1
            && *max_num_reorder_pics == params.max_num_reorder_pics
            && *max_latency_increase_plus1 == params.max_latency_increase_plus1
            && *log2_min_luma_coding_block_size_minus3
                == params.log2_min_luma_coding_block_size_minus3
            && *log2_diff_max_min_luma_coding_block_size
                == params.log2_diff_max_min_luma_coding_block_size
            && *log2_min_luma_transform_block_size_minus2
                == params.log2_min_luma_transform_block_size_minus2
            && *log2_diff_max_min_luma_transform_block_size
                == params.log2_diff_max_min_luma_transform_block_size
            && *max_transform_hierarchy_depth_inter == params.max_transform_hierarchy_depth_inter
            && *max_transform_hierarchy_depth_intra == params.max_transform_hierarchy_depth_intra
            && *amp_enabled_flag == params.amp_enabled_flag
            && *sample_adaptive_offset_enabled_flag == params.sample_adaptive_offset_enabled_flag
            && *pcm_enabled_flag == params.pcm_enabled_flag
            && *pcm_sample_bit_depth_luma_minus1 == params.pcm_sample_bit_depth_luma_minus1
            && *pcm_sample_bit_depth_chroma_minus1 == params.pcm_sample_bit_depth_chroma_minus1
            && *log2_min_pcm_luma_coding_block_size_minus3
                == params.log2_min_pcm_luma_coding_block_size_minus3
            && *log2_diff_max_min_pcm_luma_coding_block_size
                == params.log2_diff_max_min_pcm_luma_coding_block_size
            && *pcm_loop_filter_disabled_flag == params.pcm_loop_filter_disabled_flag
            && *temporal_mvp_enabled_flag == params.temporal_mvp_enabled_flag
            && *strong_intra_smoothing_enabled_flag == params.strong_intra_smoothing_enabled_flag
            && *extension_present_flag == params.extension_present_flag
            && *scc_extension_flag == params.scc_extension_flag
            && *range_extension == params.range_extension
            && *scc_extension == params.scc_extension
            && *vui == params.vui
            && *scaling_list_enabled_flag == params.scaling_list_enabled_flag
            && *scaling_list_data_present_flag == params.scaling_list_data_present_flag
            && *scaling_lists == params.scaling_lists
            && *num_short_term_ref_pic_sets == params.num_short_term_ref_pic_sets
            && *short_term_ref_pic_sets == params.short_term_ref_pic_sets
            && *long_term_ref_pics_present_flag == params.long_term_ref_pics_present_flag
            && *num_long_term_ref_pics_sps == params.num_long_term_ref_pics_sps
            && *lt_ref_pic_poc_lsb_sps == params.lt_ref_pic_poc_lsb_sps
            && *used_by_curr_pic_lt_sps_flag == params.used_by_curr_pic_lt_sps_flag;
        if sps_matches {
            Ok(())
        } else {
            Err("SPS parameter-set redefinition needs a new video session \
                 (the SPS frozen into this session differs)")
        }
    }

    /// Which parameter set's redefinition a mismatch names (checked VPS,
    /// then PPS, then SPS — a picture whose ids already matched the session
    /// can only differ inside one set's frozen contents).
    #[cfg(test)]
    fn refusal(&self, other: &Self) -> &'static str {
        if self.vps_id != other.vps_id
            || self.vps_profile_tier_level != other.vps_profile_tier_level
        {
            "VPS parameter-set redefinition needs a new video session \
             (the VPS frozen into this session differs)"
        } else if self.pps_id != other.pps_id || self.pps != other.pps {
            "PPS parameter-set redefinition needs a new video session \
             (the PPS frozen into this session differs)"
        } else {
            "SPS parameter-set redefinition needs a new video session \
             (the SPS frozen into this session differs)"
        }
    }
}

fn session_fingerprint(params: &HevcParams) -> HevcSessionFingerprint {
    let ptl = &params.profile_tier_level;
    HevcSessionFingerprint {
        vps_id: params.vps.as_ref().map(|vps| vps.video_parameter_set_id),
        sps_id: params.sps_id,
        pps_id: params.pps_id,
        video_parameter_set_id: params.video_parameter_set_id,
        coded_width: params.coded_width,
        coded_height: params.coded_height,
        display_width: params.display_width,
        display_height: params.display_height,
        bit_depth_luma_minus8: params.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: params.bit_depth_chroma_minus8,
        chroma_format_idc: params.chroma_format_idc,
        chroma_array_type: params.chroma_array_type,
        separate_colour_plane_flag: params.separate_colour_plane_flag,
        temporal_id_nesting_flag: params.temporal_id_nesting_flag,
        conformance_window_flag: params.conformance_window_flag,
        conf_win_left_offset: params.conf_win_left_offset,
        conf_win_right_offset: params.conf_win_right_offset,
        conf_win_top_offset: params.conf_win_top_offset,
        conf_win_bottom_offset: params.conf_win_bottom_offset,
        profile_tier_level: ptl.clone(),
        vps_profile_tier_level: params
            .vps
            .as_ref()
            .map(|vps| vps.profile_tier_level.clone()),
        log2_max_pic_order_cnt_lsb_minus4: params.log2_max_pic_order_cnt_lsb_minus4,
        max_sub_layers_minus1: params.max_sub_layers_minus1,
        sub_layer_ordering_info_present_flag: params.sub_layer_ordering_info_present_flag,
        max_dec_pic_buffering_minus1: params.max_dec_pic_buffering_minus1,
        max_num_reorder_pics: params.max_num_reorder_pics,
        max_latency_increase_plus1: params.max_latency_increase_plus1,
        log2_min_luma_coding_block_size_minus3: params.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: params.log2_diff_max_min_luma_coding_block_size,
        log2_min_luma_transform_block_size_minus2: params.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_luma_transform_block_size: params
            .log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: params.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: params.max_transform_hierarchy_depth_intra,
        amp_enabled_flag: params.amp_enabled_flag,
        sample_adaptive_offset_enabled_flag: params.sample_adaptive_offset_enabled_flag,
        pcm_enabled_flag: params.pcm_enabled_flag,
        pcm_sample_bit_depth_luma_minus1: params.pcm_sample_bit_depth_luma_minus1,
        pcm_sample_bit_depth_chroma_minus1: params.pcm_sample_bit_depth_chroma_minus1,
        log2_min_pcm_luma_coding_block_size_minus3: params
            .log2_min_pcm_luma_coding_block_size_minus3,
        log2_diff_max_min_pcm_luma_coding_block_size: params
            .log2_diff_max_min_pcm_luma_coding_block_size,
        pcm_loop_filter_disabled_flag: params.pcm_loop_filter_disabled_flag,
        temporal_mvp_enabled_flag: params.temporal_mvp_enabled_flag,
        strong_intra_smoothing_enabled_flag: params.strong_intra_smoothing_enabled_flag,
        extension_present_flag: params.extension_present_flag,
        scc_extension_flag: params.scc_extension_flag,
        range_extension: params.range_extension.clone(),
        scc_extension: params.scc_extension.clone(),
        vui: params.vui.clone(),
        scaling_list_enabled_flag: params.scaling_list_enabled_flag,
        scaling_list_data_present_flag: params.scaling_list_data_present_flag,
        scaling_lists: params.scaling_lists.clone(),
        num_short_term_ref_pic_sets: params.num_short_term_ref_pic_sets,
        short_term_ref_pic_sets: params.short_term_ref_pic_sets.clone(),
        long_term_ref_pics_present_flag: params.long_term_ref_pics_present_flag,
        num_long_term_ref_pics_sps: params.num_long_term_ref_pics_sps,
        lt_ref_pic_poc_lsb_sps: params.lt_ref_pic_poc_lsb_sps.clone(),
        used_by_curr_pic_lt_sps_flag: params.used_by_curr_pic_lt_sps_flag.clone(),
        pps: pps_fingerprint(params),
    }
}

/// `general_profile_idc` (raw PTL value) to `StdVideoH265ProfileIdc`; only the
/// profiles an 8-bit/10-bit 4:2:0 or 4:4:4 stream can carry are mirrored: Main,
/// Main 10, and Format Range Extensions (4 — the profile an 8-/10-bit 4:4:4
/// encoder signals; the std value is 4 in ash's `StdVideoH265ProfileIdc` table).
/// Still Picture (3) and SCC Extensions (9) keep refusing visibly.
fn std_profile_idc(general_profile_idc: u8) -> Option<u32> {
    Some(match general_profile_idc {
        1 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
        2 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
        4 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_FORMAT_RANGE_EXTENSIONS,
        _ => return None,
    })
}

/// `general_level_idc` (raw PTL value, e.g. 123 for level 4.1) to the `StdVideoH265LevelIdc`
/// ordinal the std structs carry.
fn std_level_idc(general_level_idc: u32) -> Option<u32> {
    Some(match general_level_idc {
        30 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0,
        60 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0,
        63 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1,
        90 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0,
        93 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1,
        120 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0,
        123 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1,
        150 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0,
        153 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        156 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2,
        180 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0,
        183 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
        186 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
        _ => return None,
    })
}

fn clamp_u16(value: u32) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

fn clamp_u8_i32(value: i32) -> u8 {
    u8::try_from(value).unwrap_or(if value < 0 { 0 } else { u8::MAX })
}

fn clamp_i8(value: i32) -> i8 {
    i8::try_from(value).unwrap_or(if value < 0 { i8::MIN } else { i8::MAX })
}

/// The `StdVideoH265ProfileTierLevel` for a parsed PTL: the std struct carries only the
/// general profile/level (sub-layer PTL stays in the parser mirror). A non-zero
/// `general_profile_space` has no std equivalent and refuses.
fn to_std_ptl(ptl: &HevcProfileTierLevel) -> Result<StdVideoH265ProfileTierLevel> {
    if ptl.general_profile_space != 0 {
        return bad("HEVC general_profile_space is not 0 (no StdVideoH265 equivalent)");
    }
    let profile_idc =
        std_profile_idc(ptl.general_profile_idc).ok_or(VkHevcDecodeError::BadParams(
            "HEVC general_profile_idc has no StdVideoH265 equivalent in this phase",
        ))?;
    let level_idc = std_level_idc(ptl.general_level_idc).ok_or(VkHevcDecodeError::BadParams(
        "HEVC general_level_idc has no StdVideoH265 equivalent",
    ))?;
    let mut flags = unsafe { std::mem::zeroed::<StdVideoH265ProfileTierLevelFlags>() };
    flags.set_general_tier_flag(u32::from(ptl.general_tier_flag));
    flags.set_general_progressive_source_flag(u32::from(ptl.general_progressive_source_flag));
    flags.set_general_interlaced_source_flag(u32::from(ptl.general_interlaced_source_flag));
    flags.set_general_non_packed_constraint_flag(u32::from(ptl.general_non_packed_constraint_flag));
    flags.set_general_frame_only_constraint_flag(u32::from(ptl.general_frame_only_constraint_flag));
    Ok(StdVideoH265ProfileTierLevel {
        flags,
        general_profile_idc: profile_idc,
        general_level_idc: level_idc,
    })
}

/// The SPS decoded-picture-buffer manager from the SPS sub-layer arrays.
fn sps_dec_pic_buf_mgr(params: &HevcParams) -> StdVideoH265DecPicBufMgr {
    StdVideoH265DecPicBufMgr {
        max_latency_increase_plus1: params.max_latency_increase_plus1.map(u32::from),
        max_dec_pic_buffering_minus1: params.max_dec_pic_buffering_minus1,
        max_num_reorder_pics: params.max_num_reorder_pics,
    }
}

/// The VPS decoded-picture-buffer manager from the VPS sub-layer arrays (the parser
/// mirror widens these to `u32`; the std arrays are the SPS shapes).
fn vps_dec_pic_buf_mgr(vps: &HevcVpsParams) -> StdVideoH265DecPicBufMgr {
    let to_u8 = |values: &[u32; 7]| {
        let mut out = [0u8; 7];
        for (slot, &value) in out.iter_mut().zip(values.iter()) {
            *slot = u8::try_from(value).unwrap_or(u8::MAX);
        }
        out
    };
    StdVideoH265DecPicBufMgr {
        max_latency_increase_plus1: vps.max_latency_increase_plus1,
        max_dec_pic_buffering_minus1: to_u8(&vps.max_dec_pic_buffering_minus1),
        max_num_reorder_pics: to_u8(&vps.max_num_reorder_pics),
    }
}

/// Resolved scaling lists into the std shape: DC coefficients are stored +8 (the parser
/// mirror keeps the signalled `minus8` values), and the 32x32 size has two lists in the
/// std struct. cros stores those two at matrixId 0 and 3 (its `size_id == 3` loop
/// steps matrixId by 3 and never writes slot 1), so the std lists take slots [0]
/// and [3] — reading [1] would hand the driver a zero chroma 32x32 list.
fn to_std_scaling_lists(lists: &HevcScalingLists) -> StdVideoH265ScalingLists {
    let dc16 = lists
        .scaling_list_dc_coef_minus8_16x16
        .map(|value| clamp_u8_i32(i32::from(value) + 8));
    let dc32 = [0usize, 3]
        .map(|slot| clamp_u8_i32(i32::from(lists.scaling_list_dc_coef_minus8_32x32[slot]) + 8));
    let mut list32 = [[0u8; 64]; 2];
    list32[0] = lists.scaling_list_32x32[0];
    list32[1] = lists.scaling_list_32x32[3];
    StdVideoH265ScalingLists {
        ScalingList4x4: lists.scaling_list_4x4,
        ScalingList8x8: lists.scaling_list_8x8,
        ScalingList16x16: lists.scaling_list_16x16,
        ScalingList32x32: list32,
        ScalingListDCCoef16x16: dc16,
        ScalingListDCCoef32x32: dc32,
    }
}

/// The `delta_poc_s*_minus1` syntax values for a resolved set's cumulative deltas:
/// consecutive differences minus one (spec §7.4.8 derivation inverted). A non-monotonic
/// resolved set (parser bug or crafted stream) refuses instead of wrapping.
fn delta_poc_minus1s(deltas: &[i32], positive: bool) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(deltas.len());
    let mut prev = 0i32;
    for &delta in deltas {
        let step = if positive { delta - prev } else { prev - delta };
        if step < 1 || step > i32::from(u16::MAX) + 1 {
            return bad("HEVC short-term RPS deltas are not strictly monotonic (cannot encode)");
        }
        out.push((step - 1) as u16);
        prev = delta;
    }
    Ok(out)
}

/// One resolved `HevcShortTermRefPicSet` into its std shape: the resolved
/// cumulative deltas as explicit `delta_poc_s*_minus1` differences and the
/// derived-entry used masks for every set; for an inter-predicted set the
/// reconstructed per-reference `used_by_curr_pic_flag`/`use_delta_flag`
/// bitmasks over the referenced set's positions (§7.4.8) replace the unified
/// derived-entry used mask (see the module header). A predicted set without
/// consistent mirror flags, an explicit set carrying stray reference flags,
/// or any mask bit past the std `u16` masks refuses `BadParams`.
fn to_std_short_term_ref_set(
    src: &HevcShortTermRefPicSet,
) -> Result<StdVideoH265ShortTermRefPicSet> {
    let num_negative = usize::from(src.num_negative_pics);
    let num_positive = usize::from(src.num_positive_pics);
    if num_negative > 16 || num_positive > 16 {
        return bad("HEVC short-term RPS entry count exceeds the StdVideoH265 arrays");
    }
    if src.delta_poc_s0.len() != num_negative
        || src.delta_poc_s1.len() != num_positive
        || src.used_by_curr_pic_s0.len() != num_negative
        || src.used_by_curr_pic_s1.len() != num_positive
    {
        return bad("HEVC short-term RPS mirror vectors disagree with its entry counts");
    }
    // Builds a std `u16` bitmask from per-entry flags, refusing any set bit
    // at an index the mask cannot carry instead of truncating it away.
    let to_mask = |flags: &[bool], what: &'static str| -> Result<u16> {
        let mut mask: u32 = 0;
        for (index, &set) in flags.iter().enumerate() {
            if set {
                if index >= 16 {
                    return bad(what);
                }
                mask |= 1 << index;
            }
        }
        Ok(mask as u16)
    };
    let (use_delta_flag, used_by_curr_pic_flag) = if src.inter_ref_pic_set_prediction_flag {
        if src.use_delta_flag.is_empty()
            || src.use_delta_flag.len() != src.used_by_curr_pic_flag.len()
        {
            return bad(
                "HEVC inter-predicted short-term RPS mirror flags are missing or \
                 inconsistent (cannot build the StdVideoH265 set)",
            );
        }
        (
            to_mask(
                &src.use_delta_flag,
                "HEVC inter-predicted short-term RPS use_delta_flag exceeds the \
                 StdVideoH265 u16 bitmask",
            )?,
            to_mask(
                &src.used_by_curr_pic_flag,
                "HEVC inter-predicted short-term RPS used_by_curr_pic_flag exceeds \
                 the StdVideoH265 u16 bitmask",
            )?,
        )
    } else {
        if !src.use_delta_flag.is_empty() || !src.used_by_curr_pic_flag.is_empty() {
            return bad(
                "HEVC explicit short-term RPS carries stray per-reference flags \
                 (cannot build the StdVideoH265 set)",
            );
        }
        // Unified derived-entry mask: negatives low, positives above them.
        let mut unified = vec![false; num_negative + num_positive];
        for (index, &used) in src.used_by_curr_pic_s0.iter().enumerate() {
            unified[index] = used;
        }
        for (index, &used) in src.used_by_curr_pic_s1.iter().enumerate() {
            unified[num_negative + index] = used;
        }
        (
            0,
            to_mask(
                &unified,
                "HEVC short-term RPS used_by_curr_pic_flag exceeds the \
                 StdVideoH265 u16 bitmask",
            )?,
        )
    };
    let mut flags = unsafe { std::mem::zeroed::<StdVideoH265ShortTermRefPicSetFlags>() };
    flags.set_inter_ref_pic_set_prediction_flag(u32::from(src.inter_ref_pic_set_prediction_flag));
    flags.set_delta_rps_sign(u32::from(src.delta_rps_sign));
    let mut std_set = StdVideoH265ShortTermRefPicSet {
        flags,
        delta_idx_minus1: u32::from(src.delta_idx_minus1),
        use_delta_flag,
        abs_delta_rps_minus1: src.abs_delta_rps_minus1,
        used_by_curr_pic_flag,
        used_by_curr_pic_s0_flag: 0,
        used_by_curr_pic_s1_flag: 0,
        reserved1: 0,
        reserved2: 0,
        reserved3: 0,
        num_negative_pics: src.num_negative_pics,
        num_positive_pics: src.num_positive_pics,
        delta_poc_s0_minus1: [0; 16],
        delta_poc_s1_minus1: [0; 16],
    };
    for (index, &used) in src.used_by_curr_pic_s0.iter().enumerate() {
        if used {
            std_set.used_by_curr_pic_s0_flag |= 1 << index;
        }
    }
    for (index, &used) in src.used_by_curr_pic_s1.iter().enumerate() {
        if used {
            std_set.used_by_curr_pic_s1_flag |= 1 << index;
        }
    }
    for (index, value) in delta_poc_minus1s(&src.delta_poc_s0, false)?
        .iter()
        .enumerate()
    {
        std_set.delta_poc_s0_minus1[index] = *value;
    }
    for (index, value) in delta_poc_minus1s(&src.delta_poc_s1, true)?
        .iter()
        .enumerate()
    {
        std_set.delta_poc_s1_minus1[index] = *value;
    }
    Ok(std_set)
}

/// The SPS long-term set into its std shape (used-flag bitmask + LSB array
/// over the first `num_long_term_ref_pics_sps` entries). A count past the std
/// 32-entry arrays, or mirror arrays shorter than that count, refuses
/// `BadParams` — parser-built params trim both arrays to the count.
fn to_std_long_term_sps(params: &HevcParams) -> Result<StdVideoH265LongTermRefPicsSps> {
    let count = usize::from(params.num_long_term_ref_pics_sps);
    if count > 32 {
        return bad("HEVC SPS long-term reference count exceeds the StdVideoH265 array");
    }
    if params.lt_ref_pic_poc_lsb_sps.len() < count
        || params.used_by_curr_pic_lt_sps_flag.len() < count
    {
        return bad("HEVC SPS long-term arrays are shorter than num_long_term_ref_pics_sps");
    }
    let mut used_mask: u32 = 0;
    for (index, &used) in params
        .used_by_curr_pic_lt_sps_flag
        .iter()
        .take(count)
        .enumerate()
    {
        if used {
            used_mask |= 1 << index;
        }
    }
    let mut lsb = [0u32; 32];
    for (slot, &value) in lsb
        .iter_mut()
        .zip(params.lt_ref_pic_poc_lsb_sps.iter().take(count))
    {
        *slot = value;
    }
    Ok(StdVideoH265LongTermRefPicsSps {
        used_by_curr_pic_lt_sps_flag: used_mask,
        lt_ref_pic_poc_lsb_sps: lsb,
    })
}

/// The SPS palette predictor initializer entries into their std shape
/// (`[[u16; 128]; 3]`): the first `num_palette_predictor_initializer_minus1 + 1`
/// entries per component, zero elsewhere. An entry past the std `u16` range
/// or a count past the 128-entry arrays refuses `BadParams` (parser-built
/// counts are bounded by `palette_max_size + delta` in cros already).
fn to_std_sps_palette(ext: &HevcSpsSccExtension) -> Result<StdVideoH265PredictorPaletteEntries> {
    let count = usize::from(ext.num_palette_predictor_initializer_minus1) + 1;
    if count > 128 {
        return bad("HEVC SPS palette predictor initializer count exceeds the StdVideoH265 array");
    }
    let mut entries = [[0u16; 128]; 3];
    for (component, slot) in entries.iter_mut().enumerate() {
        for (index, &value) in ext.palette_predictor_initializer[component][..count]
            .iter()
            .enumerate()
        {
            *slot.get_mut(index).expect("count checked against 128") = u16::try_from(value)
                .map_err(|_| {
                    VkHevcDecodeError::BadParams(
                        "HEVC SPS palette predictor initializer entry exceeds the \
                         StdVideoH265 u16 entries",
                    )
                })?;
        }
    }
    Ok(StdVideoH265PredictorPaletteEntries {
        PredictorPaletteEntries: entries,
    })
}

/// The PPS palette predictor initializer entries into their std shape: the
/// first `num_palette_predictor_initializers` entries per component (cros
/// stores `u8`, so every entry fits the std `u16` shape; a count past the
/// 128-entry arrays refuses `BadParams`).
fn to_std_pps_palette(ext: &HevcPpsSccExtension) -> Result<StdVideoH265PredictorPaletteEntries> {
    let count = usize::from(ext.num_palette_predictor_initializers);
    if count > 128 {
        return bad("HEVC PPS palette predictor initializer count exceeds the StdVideoH265 array");
    }
    let mut entries = [[0u16; 128]; 3];
    for (component, slot) in entries.iter_mut().enumerate() {
        for (index, &value) in ext.palette_predictor_initializer[component][..count]
            .iter()
            .enumerate()
        {
            slot[index] = u16::from(value);
        }
    }
    Ok(StdVideoH265PredictorPaletteEntries {
        PredictorPaletteEntries: entries,
    })
}

/// The SPS VUI scalars into the std shape. HRD parameter sets stay in the parser
/// mirror, so the HRD present flag stays clear (the H.264 path's treatment).
fn to_std_vui(vui: &HevcVuiParams) -> StdVideoH265SequenceParameterSetVui {
    let mut flags = unsafe { std::mem::zeroed::<StdVideoH265SpsVuiFlags>() };
    flags.set_aspect_ratio_info_present_flag(u32::from(vui.aspect_ratio_info_present_flag));
    flags.set_overscan_info_present_flag(u32::from(vui.overscan_info_present_flag));
    flags.set_overscan_appropriate_flag(u32::from(vui.overscan_appropriate_flag));
    flags.set_video_signal_type_present_flag(u32::from(vui.video_signal_type_present_flag));
    flags.set_video_full_range_flag(u32::from(vui.video_full_range_flag));
    flags.set_colour_description_present_flag(u32::from(vui.colour_description_present_flag));
    flags.set_chroma_loc_info_present_flag(u32::from(vui.chroma_loc_info_present_flag));
    flags.set_neutral_chroma_indication_flag(u32::from(vui.neutral_chroma_indication_flag));
    flags.set_field_seq_flag(u32::from(vui.field_seq_flag));
    flags.set_frame_field_info_present_flag(u32::from(vui.frame_field_info_present_flag));
    flags.set_default_display_window_flag(u32::from(vui.default_display_window_flag));
    flags.set_vui_timing_info_present_flag(u32::from(vui.timing_info_present_flag));
    flags.set_vui_poc_proportional_to_timing_flag(u32::from(vui.poc_proportional_to_timing_flag));
    // vui_hrd_parameters_present_flag stays clear: the HRD sets are not mirrored.
    flags.set_bitstream_restriction_flag(u32::from(vui.bitstream_restriction_flag));
    flags.set_tiles_fixed_structure_flag(u32::from(vui.tiles_fixed_structure_flag));
    flags.set_motion_vectors_over_pic_boundaries_flag(u32::from(
        vui.motion_vectors_over_pic_boundaries_flag,
    ));
    flags.set_restricted_ref_pic_lists_flag(u32::from(vui.restricted_ref_pic_lists_flag));
    StdVideoH265SequenceParameterSetVui {
        flags,
        aspect_ratio_idc: vui.aspect_ratio_idc,
        sar_width: clamp_u16(vui.sar_width),
        sar_height: clamp_u16(vui.sar_height),
        video_format: vui.video_format,
        colour_primaries: clamp_u8_i32(vui.colour_primaries as i32),
        transfer_characteristics: clamp_u8_i32(vui.transfer_characteristics as i32),
        matrix_coeffs: clamp_u8_i32(vui.matrix_coeffs as i32),
        chroma_sample_loc_type_top_field: clamp_u8_i32(vui.chroma_sample_loc_type_top_field as i32),
        chroma_sample_loc_type_bottom_field: clamp_u8_i32(
            vui.chroma_sample_loc_type_bottom_field as i32,
        ),
        reserved1: 0,
        reserved2: 0,
        def_disp_win_left_offset: clamp_u16(vui.def_disp_win_left_offset),
        def_disp_win_right_offset: clamp_u16(vui.def_disp_win_right_offset),
        def_disp_win_top_offset: clamp_u16(vui.def_disp_win_top_offset),
        def_disp_win_bottom_offset: clamp_u16(vui.def_disp_win_bottom_offset),
        vui_num_units_in_tick: vui.num_units_in_tick,
        vui_time_scale: vui.time_scale,
        vui_num_ticks_poc_diff_one_minus1: vui.num_ticks_poc_diff_one_minus1,
        min_spatial_segmentation_idc: clamp_u16(vui.min_spatial_segmentation_idc),
        reserved3: 0,
        max_bytes_per_pic_denom: clamp_u8_i32(vui.max_bytes_per_pic_denom as i32),
        max_bits_per_min_cu_denom: clamp_u8_i32(vui.max_bits_per_min_cu_denom as i32),
        log2_max_mv_length_horizontal: clamp_u8_i32(vui.log2_max_mv_length_horizontal as i32),
        log2_max_mv_length_vertical: clamp_u8_i32(vui.log2_max_mv_length_vertical as i32),
        pHrdParameters: ptr::null(),
    }
}

/// The VPS/PPS/SPS session data in `Std*` shapes, owned stably behind a `Box` so the raw
/// pointers inside the structs stay valid for the session's life. Pointers are fixed up
/// once by [`OwnedStdHevcParams::fixup`].
struct OwnedStdHevcParams {
    vps: Option<StdVideoH265VideoParameterSet>,
    sps: StdVideoH265SequenceParameterSet,
    pps: StdVideoH265PictureParameterSet,
    ptl: StdVideoH265ProfileTierLevel,
    /// The VPS's own signalled PTL, mirrored independently of the SPS PTL
    /// (inline in this `Box`, so its fixed-up pointer is stable like `ptl`).
    vps_ptl: Option<StdVideoH265ProfileTierLevel>,
    mgr_sps: StdVideoH265DecPicBufMgr,
    mgr_vps: Option<StdVideoH265DecPicBufMgr>,
    sps_lists: Option<StdVideoH265ScalingLists>,
    pps_lists: Option<StdVideoH265ScalingLists>,
    short_term_sets: Vec<StdVideoH265ShortTermRefPicSet>,
    long_term: Option<StdVideoH265LongTermRefPicsSps>,
    vui: Option<StdVideoH265SequenceParameterSetVui>,
    sps_palette: Option<StdVideoH265PredictorPaletteEntries>,
    pps_palette: Option<StdVideoH265PredictorPaletteEntries>,
}

/// Whether the SPS signalled short-term RPS count matches the resolved sets
/// handed to the driver, and stays within the spec's 32-set range: a count
/// naming sets the array does not carry (or the reverse) is invalid input to
/// the driver, exactly the contract `vk_decode::poc_offsets_valid` enforces
/// for the H.264 SPS arrays (a null/short array with a nonzero count is
/// refused by the driver or read out of bounds). Pure.
fn hevc_short_term_sets_valid(num_short_term_ref_pic_sets: u8, sets_len: usize) -> bool {
    u32::from(num_short_term_ref_pic_sets) <= 32
        && sets_len == usize::from(num_short_term_ref_pic_sets)
}

impl OwnedStdHevcParams {
    /// Mirrors `params` (VPS/SPS/PPS) into the `Std*` structs. Refusals name the exact
    /// field that cannot be represented at the stage that needs it.
    fn build(params: &HevcParams) -> Result<Box<Self>> {
        if !hevc_short_term_sets_valid(
            params.num_short_term_ref_pic_sets,
            params.short_term_ref_pic_sets.len(),
        ) {
            return bad("SPS short-term reference picture sets do not match \
                 num_short_term_ref_pic_sets (StdVideoH265SequenceParameterSet \
                 would name sets pShortTermRefPicSet does not carry)");
        }
        let ptl = to_std_ptl(&params.profile_tier_level)?;
        let mgr_sps = sps_dec_pic_buf_mgr(params);
        // Scaling lists ride along only when the bitstream signals their data (the
        // parser's resolved lists); absent data keeps null pointers (driver defaults).
        let sps_lists = params
            .scaling_list_data_present_flag
            .then(|| to_std_scaling_lists(&params.scaling_lists));
        // The PPS pointer stays null while `pps_scaling_list_data_present_flag`
        // is clear, even when the SPS signals lists: the driver then applies
        // the SPS lists itself, instead of a duplicate PPS copy under a clear flag.
        let pps_lists = params
            .pps_scaling_list_data_present_flag
            .then(|| to_std_scaling_lists(&params.pps_scaling_lists));
        let mut short_term_sets = Vec::with_capacity(params.short_term_ref_pic_sets.len());
        for set in &params.short_term_ref_pic_sets {
            short_term_sets.push(to_std_short_term_ref_set(set)?);
        }
        let long_term = params
            .long_term_ref_pics_present_flag
            .then(|| to_std_long_term_sps(params))
            .transpose()?;
        // Palette predictor initializers ride along exactly when the
        // corresponding present flag is set; otherwise the SPS/PPS pointers
        // stay null and the driver applies the spec zero/SPS derivation.
        let sps_palette = params
            .scc_extension
            .as_ref()
            .filter(|ext| ext.palette_predictor_initializers_present_flag)
            .map(to_std_sps_palette)
            .transpose()?;
        let pps_palette = params
            .pps_scc_extension
            .as_ref()
            .filter(|ext| ext.palette_predictor_initializers_present_flag)
            .map(to_std_pps_palette)
            .transpose()?;
        let vui = params.vui.as_ref().map(to_std_vui);
        let range = params.range_extension.as_ref();
        let scc = params.scc_extension.as_ref();
        let mut sps_flags = unsafe { std::mem::zeroed::<StdVideoH265SpsFlags>() };
        sps_flags.set_sps_temporal_id_nesting_flag(u32::from(params.temporal_id_nesting_flag));
        sps_flags.set_separate_colour_plane_flag(u32::from(params.separate_colour_plane_flag));
        sps_flags.set_conformance_window_flag(u32::from(params.conformance_window_flag));
        sps_flags.set_sps_sub_layer_ordering_info_present_flag(u32::from(
            params.sub_layer_ordering_info_present_flag,
        ));
        sps_flags.set_scaling_list_enabled_flag(u32::from(params.scaling_list_enabled_flag));
        sps_flags.set_sps_scaling_list_data_present_flag(u32::from(
            params.scaling_list_data_present_flag,
        ));
        sps_flags.set_amp_enabled_flag(u32::from(params.amp_enabled_flag));
        sps_flags.set_sample_adaptive_offset_enabled_flag(u32::from(
            params.sample_adaptive_offset_enabled_flag,
        ));
        sps_flags.set_pcm_enabled_flag(u32::from(params.pcm_enabled_flag));
        sps_flags
            .set_pcm_loop_filter_disabled_flag(u32::from(params.pcm_loop_filter_disabled_flag));
        sps_flags
            .set_long_term_ref_pics_present_flag(u32::from(params.long_term_ref_pics_present_flag));
        sps_flags.set_sps_temporal_mvp_enabled_flag(u32::from(params.temporal_mvp_enabled_flag));
        sps_flags.set_strong_intra_smoothing_enabled_flag(u32::from(
            params.strong_intra_smoothing_enabled_flag,
        ));
        sps_flags.set_vui_parameters_present_flag(u32::from(params.vui.is_some()));
        sps_flags.set_sps_extension_present_flag(u32::from(params.extension_present_flag));
        sps_flags.set_sps_range_extension_flag(u32::from(range.is_some()));
        sps_flags.set_transform_skip_rotation_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.transform_skip_rotation_enabled_flag),
        ));
        sps_flags.set_transform_skip_context_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.transform_skip_context_enabled_flag),
        ));
        sps_flags.set_implicit_rdpcm_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.implicit_rdpcm_enabled_flag),
        ));
        sps_flags.set_explicit_rdpcm_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.explicit_rdpcm_enabled_flag),
        ));
        sps_flags.set_extended_precision_processing_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.extended_precision_processing_flag),
        ));
        sps_flags.set_intra_smoothing_disabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.intra_smoothing_disabled_flag),
        ));
        sps_flags.set_high_precision_offsets_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.high_precision_offsets_enabled_flag),
        ));
        sps_flags.set_persistent_rice_adaptation_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.persistent_rice_adaptation_enabled_flag),
        ));
        sps_flags.set_cabac_bypass_alignment_enabled_flag(u32::from(
            range
                .as_ref()
                .is_some_and(|ext| ext.cabac_bypass_alignment_enabled_flag),
        ));
        sps_flags.set_sps_scc_extension_flag(u32::from(params.scc_extension_flag));
        sps_flags.set_sps_curr_pic_ref_enabled_flag(u32::from(
            scc.as_ref()
                .is_some_and(|ext| ext.curr_pic_ref_enabled_flag),
        ));
        sps_flags.set_palette_mode_enabled_flag(u32::from(
            scc.as_ref()
                .is_some_and(|ext| ext.palette_mode_enabled_flag),
        ));
        sps_flags.set_sps_palette_predictor_initializers_present_flag(u32::from(
            scc.as_ref()
                .is_some_and(|ext| ext.palette_predictor_initializers_present_flag),
        ));
        sps_flags.set_intra_boundary_filtering_disabled_flag(u32::from(
            scc.as_ref()
                .is_some_and(|ext| ext.intra_boundary_filtering_disabled_flag),
        ));
        let mut pps_flags = unsafe { std::mem::zeroed::<StdVideoH265PpsFlags>() };
        pps_flags.set_dependent_slice_segments_enabled_flag(u32::from(
            params.dependent_slice_segments_enabled_flag,
        ));
        pps_flags.set_output_flag_present_flag(u32::from(params.output_flag_present_flag));
        pps_flags
            .set_sign_data_hiding_enabled_flag(u32::from(params.sign_data_hiding_enabled_flag));
        pps_flags.set_cabac_init_present_flag(u32::from(params.cabac_init_present_flag));
        pps_flags.set_constrained_intra_pred_flag(u32::from(params.constrained_intra_pred_flag));
        pps_flags.set_transform_skip_enabled_flag(u32::from(params.transform_skip_enabled_flag));
        pps_flags.set_cu_qp_delta_enabled_flag(u32::from(params.cu_qp_delta_enabled_flag));
        pps_flags.set_pps_slice_chroma_qp_offsets_present_flag(u32::from(
            params.slice_chroma_qp_offsets_present_flag,
        ));
        pps_flags.set_weighted_pred_flag(u32::from(params.weighted_pred_flag));
        pps_flags.set_weighted_bipred_flag(u32::from(params.weighted_bipred_flag));
        pps_flags
            .set_transquant_bypass_enabled_flag(u32::from(params.transquant_bypass_enabled_flag));
        pps_flags.set_tiles_enabled_flag(u32::from(params.tiles_enabled_flag));
        pps_flags.set_entropy_coding_sync_enabled_flag(u32::from(
            params.entropy_coding_sync_enabled_flag,
        ));
        pps_flags.set_uniform_spacing_flag(u32::from(params.uniform_spacing_flag));
        pps_flags.set_loop_filter_across_tiles_enabled_flag(u32::from(
            params.loop_filter_across_tiles_enabled_flag,
        ));
        pps_flags.set_pps_loop_filter_across_slices_enabled_flag(u32::from(
            params.loop_filter_across_slices_enabled_flag,
        ));
        pps_flags.set_deblocking_filter_control_present_flag(u32::from(
            params.deblocking_filter_control_present_flag,
        ));
        pps_flags.set_deblocking_filter_override_enabled_flag(u32::from(
            params.deblocking_filter_override_enabled_flag,
        ));
        pps_flags.set_pps_deblocking_filter_disabled_flag(u32::from(
            params.deblocking_filter_disabled_flag,
        ));
        pps_flags.set_pps_scaling_list_data_present_flag(u32::from(
            params.pps_scaling_list_data_present_flag,
        ));
        pps_flags
            .set_lists_modification_present_flag(u32::from(params.lists_modification_present_flag));
        pps_flags.set_slice_segment_header_extension_present_flag(u32::from(
            params.slice_segment_header_extension_present_flag,
        ));
        pps_flags.set_pps_extension_present_flag(u32::from(params.pps_extension_present_flag));
        let pps_range = params.pps_range_extension.as_ref();
        let pps_scc = params.pps_scc_extension.as_ref();
        pps_flags.set_cross_component_prediction_enabled_flag(u32::from(
            pps_range
                .as_ref()
                .is_some_and(|ext| ext.cross_component_prediction_enabled_flag),
        ));
        pps_flags.set_chroma_qp_offset_list_enabled_flag(u32::from(
            pps_range
                .as_ref()
                .is_some_and(|ext| ext.chroma_qp_offset_list_enabled_flag),
        ));
        pps_flags.set_pps_curr_pic_ref_enabled_flag(u32::from(
            pps_scc
                .as_ref()
                .is_some_and(|ext| ext.curr_pic_ref_enabled_flag),
        ));
        pps_flags.set_residual_adaptive_colour_transform_enabled_flag(u32::from(
            pps_scc
                .as_ref()
                .is_some_and(|ext| ext.residual_adaptive_colour_transform_enabled_flag),
        ));
        pps_flags.set_pps_slice_act_qp_offsets_present_flag(u32::from(
            pps_scc
                .as_ref()
                .is_some_and(|ext| ext.slice_act_qp_offsets_present_flag),
        ));
        pps_flags.set_pps_palette_predictor_initializers_present_flag(u32::from(
            pps_scc
                .as_ref()
                .is_some_and(|ext| ext.palette_predictor_initializers_present_flag),
        ));
        pps_flags.set_monochrome_palette_flag(u32::from(
            pps_scc
                .as_ref()
                .is_some_and(|ext| ext.monochrome_palette_flag),
        ));
        pps_flags.set_pps_range_extension_flag(u32::from(pps_range.is_some()));
        let mut column_width = [0u16; 19];
        for (slot, &value) in column_width
            .iter_mut()
            .zip(params.column_width_minus1.iter())
        {
            *slot = clamp_u16(value);
        }
        let mut row_height = [0u16; 21];
        for (slot, &value) in row_height.iter_mut().zip(params.row_height_minus1.iter()) {
            *slot = clamp_u16(value);
        }
        let mut cb_offsets = [0i8; 6];
        let mut cr_offsets = [0i8; 6];
        if let Some(ext) = pps_range {
            for (slot, &value) in cb_offsets.iter_mut().zip(ext.cb_qp_offset_list.iter()) {
                *slot = clamp_i8(value);
            }
            for (slot, &value) in cr_offsets.iter_mut().zip(ext.cr_qp_offset_list.iter()) {
                *slot = clamp_i8(value);
            }
        }
        let vps_ptl = params
            .vps
            .as_ref()
            .map(|vps_params| to_std_ptl(&vps_params.profile_tier_level))
            .transpose()?;
        let (mgr_vps, vps) = match params.vps.as_ref() {
            Some(vps_params) => {
                let mut vps_flags = unsafe { std::mem::zeroed::<StdVideoH265VpsFlags>() };
                vps_flags.set_vps_temporal_id_nesting_flag(u32::from(
                    vps_params.temporal_id_nesting_flag,
                ));
                vps_flags.set_vps_sub_layer_ordering_info_present_flag(u32::from(
                    vps_params.sub_layer_ordering_info_present_flag,
                ));
                // vps_timing_info_present_flag / poc-proportional-to-timing stay clear:
                // those fields are not mirrored in HevcVpsParams (module header).
                let mgr = vps_dec_pic_buf_mgr(vps_params);
                let vps = StdVideoH265VideoParameterSet {
                    flags: vps_flags,
                    vps_video_parameter_set_id: vps_params.video_parameter_set_id,
                    vps_max_sub_layers_minus1: vps_params.max_sub_layers_minus1,
                    reserved1: 0,
                    reserved2: 0,
                    vps_num_units_in_tick: 0,
                    vps_time_scale: 0,
                    vps_num_ticks_poc_diff_one_minus1: 0,
                    reserved3: 0,
                    pDecPicBufMgr: ptr::null(),
                    pHrdParameters: ptr::null(),
                    pProfileTierLevel: ptr::null(),
                };
                (Some(mgr), Some(vps))
            }
            None => (None, None),
        };
        let owned = Self {
            vps,
            sps: StdVideoH265SequenceParameterSet {
                flags: sps_flags,
                chroma_format_idc: std_chroma_format_idc(params.chroma_format_idc)?,
                pic_width_in_luma_samples: params.coded_width,
                pic_height_in_luma_samples: params.coded_height,
                sps_video_parameter_set_id: params.video_parameter_set_id,
                sps_max_sub_layers_minus1: params.max_sub_layers_minus1,
                sps_seq_parameter_set_id: params.sps_id,
                bit_depth_luma_minus8: params.bit_depth_luma_minus8,
                bit_depth_chroma_minus8: params.bit_depth_chroma_minus8,
                log2_max_pic_order_cnt_lsb_minus4: params.log2_max_pic_order_cnt_lsb_minus4,
                log2_min_luma_coding_block_size_minus3: params
                    .log2_min_luma_coding_block_size_minus3,
                log2_diff_max_min_luma_coding_block_size: params
                    .log2_diff_max_min_luma_coding_block_size,
                log2_min_luma_transform_block_size_minus2: params
                    .log2_min_luma_transform_block_size_minus2,
                log2_diff_max_min_luma_transform_block_size: params
                    .log2_diff_max_min_luma_transform_block_size,
                max_transform_hierarchy_depth_inter: params.max_transform_hierarchy_depth_inter,
                max_transform_hierarchy_depth_intra: params.max_transform_hierarchy_depth_intra,
                num_short_term_ref_pic_sets: params.num_short_term_ref_pic_sets,
                num_long_term_ref_pics_sps: params.num_long_term_ref_pics_sps,
                pcm_sample_bit_depth_luma_minus1: params.pcm_sample_bit_depth_luma_minus1,
                pcm_sample_bit_depth_chroma_minus1: params.pcm_sample_bit_depth_chroma_minus1,
                log2_min_pcm_luma_coding_block_size_minus3: params
                    .log2_min_pcm_luma_coding_block_size_minus3,
                log2_diff_max_min_pcm_luma_coding_block_size: params
                    .log2_diff_max_min_pcm_luma_coding_block_size,
                reserved1: 0,
                reserved2: 0,
                palette_max_size: scc.as_ref().map_or(0, |ext| ext.palette_max_size),
                delta_palette_max_predictor_size: scc
                    .map_or(0, |ext| ext.delta_palette_max_predictor_size),
                motion_vector_resolution_control_idc: scc
                    .map_or(0, |ext| ext.motion_vector_resolution_control_idc),
                sps_num_palette_predictor_initializers_minus1: scc
                    .map_or(0, |ext| ext.num_palette_predictor_initializer_minus1),
                conf_win_left_offset: params.conf_win_left_offset,
                conf_win_right_offset: params.conf_win_right_offset,
                conf_win_top_offset: params.conf_win_top_offset,
                conf_win_bottom_offset: params.conf_win_bottom_offset,
                pProfileTierLevel: ptr::null(),
                pDecPicBufMgr: ptr::null(),
                pScalingLists: ptr::null(),
                pShortTermRefPicSet: ptr::null(),
                pLongTermRefPicsSps: ptr::null(),
                pSequenceParameterSetVui: ptr::null(),
                pPredictorPaletteEntries: ptr::null(),
            },
            pps: StdVideoH265PictureParameterSet {
                flags: pps_flags,
                pps_pic_parameter_set_id: params.pps_id,
                pps_seq_parameter_set_id: params.sps_id,
                sps_video_parameter_set_id: params.video_parameter_set_id,
                num_extra_slice_header_bits: params.num_extra_slice_header_bits,
                num_ref_idx_l0_default_active_minus1: params.num_ref_idx_l0_default_active_minus1,
                num_ref_idx_l1_default_active_minus1: params.num_ref_idx_l1_default_active_minus1,
                init_qp_minus26: params.init_qp_minus26,
                diff_cu_qp_delta_depth: params.diff_cu_qp_delta_depth,
                pps_cb_qp_offset: params.cb_qp_offset,
                pps_cr_qp_offset: params.cr_qp_offset,
                pps_beta_offset_div2: params.beta_offset_div2,
                pps_tc_offset_div2: params.tc_offset_div2,
                log2_parallel_merge_level_minus2: params.log2_parallel_merge_level_minus2,
                log2_max_transform_skip_block_size_minus2: pps_range.as_ref().map_or(0, |ext| {
                    clamp_u8_i32(ext.log2_max_transform_skip_block_size_minus2 as i32)
                }),
                diff_cu_chroma_qp_offset_depth: pps_range.as_ref().map_or(0, |ext| {
                    clamp_u8_i32(ext.diff_cu_chroma_qp_offset_depth as i32)
                }),
                chroma_qp_offset_list_len_minus1: pps_range.as_ref().map_or(0, |ext| {
                    clamp_u8_i32(ext.chroma_qp_offset_list_len_minus1 as i32)
                }),
                cb_qp_offset_list: cb_offsets,
                cr_qp_offset_list: cr_offsets,
                log2_sao_offset_scale_luma: pps_range
                    .map_or(0, |ext| clamp_u8_i32(ext.log2_sao_offset_scale_luma as i32)),
                log2_sao_offset_scale_chroma: pps_range.as_ref().map_or(0, |ext| {
                    clamp_u8_i32(ext.log2_sao_offset_scale_chroma as i32)
                }),
                pps_act_y_qp_offset_plus5: pps_scc
                    .as_ref()
                    .map_or(0, |ext| ext.act_y_qp_offset_plus5),
                pps_act_cb_qp_offset_plus5: pps_scc
                    .as_ref()
                    .map_or(0, |ext| ext.act_cb_qp_offset_plus5),
                pps_act_cr_qp_offset_plus3: pps_scc
                    .as_ref()
                    .map_or(0, |ext| ext.act_cr_qp_offset_plus3),
                pps_num_palette_predictor_initializers: pps_scc
                    .map_or(0, |ext| ext.num_palette_predictor_initializers),
                luma_bit_depth_entry_minus8: pps_scc
                    .map_or(0, |ext| ext.luma_bit_depth_entry_minus8),
                chroma_bit_depth_entry_minus8: pps_scc
                    .map_or(0, |ext| ext.chroma_bit_depth_entry_minus8),
                num_tile_columns_minus1: params.num_tile_columns_minus1,
                num_tile_rows_minus1: params.num_tile_rows_minus1,
                reserved1: 0,
                reserved2: 0,
                column_width_minus1: column_width,
                row_height_minus1: row_height,
                reserved3: 0,
                pScalingLists: ptr::null(),
                pPredictorPaletteEntries: ptr::null(),
            },
            ptl,
            vps_ptl,
            mgr_sps,
            mgr_vps,
            sps_lists,
            pps_lists,
            short_term_sets,
            long_term,
            vui,
            sps_palette,
            pps_palette,
        };
        // Box first, fix up second: the internal pointers must address the boxed
        // allocation, never the stack local they were built in.
        let mut boxed = Box::new(owned);
        boxed.fixup();
        Ok(boxed)
    }

    /// Points the SPS/PPS/VPS pointers at this struct's own fields. Call once the struct
    /// is behind its final `Box` (the box move is what stability rests on; the
    /// short-term-set vector's heap buffer does not move with the box).
    fn fixup(&mut self) {
        self.sps.pProfileTierLevel = ptr::from_ref(&self.ptl);
        self.sps.pDecPicBufMgr = ptr::from_ref(&self.mgr_sps);
        self.sps.pScalingLists = self.sps_lists.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.sps.pShortTermRefPicSet = if self.short_term_sets.is_empty() {
            ptr::null()
        } else {
            self.short_term_sets.as_ptr()
        };
        self.sps.pLongTermRefPicsSps = self.long_term.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.sps.pSequenceParameterSetVui = self.vui.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.sps.pPredictorPaletteEntries =
            self.sps_palette.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.pps.pScalingLists = self.pps_lists.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.pps.pPredictorPaletteEntries =
            self.pps_palette.as_ref().map_or(ptr::null(), ptr::from_ref);
        if let (Some(vps), Some(mgr)) = (self.vps.as_mut(), self.mgr_vps.as_ref()) {
            vps.pDecPicBufMgr = ptr::from_ref(mgr);
            // The VPS struct carries the VPS's own signalled PTL, mirrored
            // independently of the SPS PTL (encoders usually signal identical
            // values in both, but nothing here assumes it).
            vps.pProfileTierLevel = self.vps_ptl.as_ref().map_or(ptr::null(), ptr::from_ref);
        }
    }
}

/// Maps HEVC SPS `chroma_format_idc` (`0..=3`) to `StdVideoH265ChromaFormatIdc`.
fn std_chroma_format_idc(chroma_format_idc: u8) -> Result<vk::native::StdVideoH265ChromaFormatIdc> {
    match chroma_format_idc {
        0 => {
            Ok(vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_MONOCHROME)
        }
        1 => Ok(vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420),
        2 => Ok(vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_422),
        3 => Ok(vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_444),
        _ => bad("HEVC chroma_format_idc is out of range (expected 0..=3)"),
    }
}

/// The `VkVideoProfileInfoKHR` (+ usage-hints and H.265 chain) for `params`:
/// the SPS chroma (4:2:0 or 4:4:4 — the caps/format queries then only answer
/// with formats of that chroma, and the shared pick requires the two-plane
/// format of it), the SPS depths (8 or 10 bits), the PTL's general profile.
/// Returns the usage-hints struct alongside so every caller keeps the whole
/// chain alive: chain them (then the usage struct) via
/// `profile.push_next(&mut usage).push_next(&mut h265_profile)`, mirroring the
/// H.264 session (`vk_decode::video_profile`).
fn video_profile_hevc(
    params: &HevcParams,
) -> Result<(
    vk::VideoProfileInfoKHR<'static>,
    vk::VideoDecodeUsageInfoKHR<'static>,
    vk::VideoDecodeH265ProfileInfoKHR<'static>,
)> {
    let profile_idc = std_profile_idc(params.profile_tier_level.general_profile_idc).ok_or(
        VkHevcDecodeError::BadParams(
            "HEVC general_profile_idc has no StdVideoH265 equivalent in this phase",
        ),
    )?;
    let depth = |minus8: u8| match minus8 {
        0 => Ok(vk::VideoComponentBitDepthFlagsKHR::TYPE_8),
        2 => Ok(vk::VideoComponentBitDepthFlagsKHR::TYPE_10),
        _ => bad("only 8- or 10-bit 4:2:0/4:4:4 HEVC opens in the native Vulkan session"),
    };
    let subsampling = match params.chroma_format_idc {
        1 => vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
        3 => vk::VideoChromaSubsamplingFlagsKHR::TYPE_444,
        _ => {
            return bad(
                "only 4:2:0 or 4:4:4 HEVC opens in the native Vulkan session \
                 (4:2:2 and mono are refused here)",
            );
        }
    };
    Ok((
        vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H265)
            .chroma_subsampling(subsampling)
            .luma_bit_depth(depth(params.bit_depth_luma_minus8)?)
            .chroma_bit_depth(depth(params.bit_depth_chroma_minus8)?),
        vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::DEFAULT),
        vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(profile_idc),
    ))
}

/// Appends one access unit's slice segments to `out` as Annex-B NAL units (fresh
/// start codes, payload ranges verbatim) and returns each segment's offset in `out` —
/// the `pSliceSegmentOffsets` the H.265 picture info points at, the same packing the
/// H.264 path uses.
fn pack_hevc_slice_ranges(
    au: &[u8],
    info: &HevcPictureInfo,
    out: &mut impl BitstreamSink,
) -> Result<Vec<u32>> {
    let mut offsets = Vec::with_capacity(info.slices.len());
    for slice in &info.slices {
        let start = u32::try_from(out.byte_len()).map_err(|_| VkHevcDecodeError::Overflow)?;
        offsets.push(start);
        out.append(&[0, 0, 0, 1])
            .ok_or(VkHevcDecodeError::Overflow)?;
        out.append(
            au.get(slice.nal_range.clone())
                .ok_or(VkHevcDecodeError::Overflow)?,
        )
        .ok_or(VkHevcDecodeError::Overflow)?;
    }
    Ok(offsets)
}

/// `ue(v)` code length in bits (the `st_ref_pic_set` syntax count below).
fn ue_bits(value: u32) -> u32 {
    let code_num = value + 1;
    2 * (32 - code_num.leading_zeros()) - 1
}

/// Bit length of a non-predicted slice-signalled `st_ref_pic_set( )` (HEVC §7.3.7
/// syntax, counted from the resolved deltas): the leading
/// `inter_ref_pic_set_prediction_flag` bit when `sps.num_short_term_ref_pic_sets > 0`
/// (`StRpsIdx == num_short_term_ref_pic_sets != 0`), then `ue(num_negative) +
/// ue(num_positive)`, then per entry `ue(delta_poc_s*_minus1) + 1` used-by-current bit.
fn st_ref_pic_set_bits(set: &HevcShortTermRefPicSet, has_sps_sets: bool) -> Result<u32> {
    let mut bits = u32::from(has_sps_sets)
        + ue_bits(u32::from(set.num_negative_pics))
        + ue_bits(u32::from(set.num_positive_pics));
    for &minus1 in delta_poc_minus1s(&set.delta_poc_s0, false)?.iter() {
        bits += ue_bits(u32::from(minus1)) + 1;
    }
    for &minus1 in delta_poc_minus1s(&set.delta_poc_s1, true)?.iter() {
        bits += ue_bits(u32::from(minus1)) + 1;
    }
    Ok(bits)
}

/// Bit length of an inter-predicted slice-signalled `st_ref_pic_set( )` plus
/// the referenced SPS set's `NumDeltaPocs` (for
/// `NumDeltaPocsOfRefRpsIdx`): the inter-prediction bit, `ue(delta_idx_minus1)`,
/// the sign bit, `ue(abs_delta_rps_minus1)`, then per referenced position one
/// used-by-current bit and — where that bit is clear — one `use_delta_flag`
/// bit, all counted from the parser-reconstructed mirror flags. A missing
/// referenced SPS set, or mirror flags that do not cover exactly the
/// referenced set's positions, refuses `BadParams`.
fn predicted_st_ref_pic_set_bits(info: &HevcPictureInfo) -> Result<(u32, u32)> {
    let set = &info.short_term_ref_pic_set;
    if info.params.num_short_term_ref_pic_sets == 0
        || set.use_delta_flag.is_empty()
        || set.use_delta_flag.len() != set.used_by_curr_pic_flag.len()
    {
        return bad(
            "slice-signalled inter-predicted short-term RPS mirror flags are missing \
             (NumBitsForSTRefPicSetInSlice cannot be derived)",
        );
    }
    let ref_idx = u32::from(info.curr_rps_idx)
        .checked_sub(u32::from(set.delta_idx_minus1) + 1)
        .and_then(|index| usize::try_from(index).ok())
        .and_then(|index| info.params.short_term_ref_pic_sets.get(index))
        .ok_or(VkHevcDecodeError::BadParams(
            "slice-signalled inter-predicted short-term RPS references a missing SPS \
             short-term set (NumBitsForSTRefPicSetInSlice cannot be derived)",
        ))?;
    if set.use_delta_flag.len() != ref_idx.num_delta_pocs as usize + 1 {
        return bad(
            "slice-signalled inter-predicted short-term RPS mirror flags do not cover \
             the referenced set's positions (NumBitsForSTRefPicSetInSlice cannot be \
             derived)",
        );
    }
    let mut bits = 1
        + ue_bits(u32::from(set.delta_idx_minus1))
        + 1
        + ue_bits(u32::from(set.abs_delta_rps_minus1));
    for &used in &set.used_by_curr_pic_flag {
        bits += 1 + u32::from(!used);
    }
    Ok((bits, ref_idx.num_delta_pocs))
}

fn short_term_poc(info: &HevcPictureInfo, delta: i32) -> Result<i32> {
    info.poc
        .checked_add(delta)
        .ok_or(VkHevcDecodeError::BadParams(
            "HEVC short-term picture order count overflow",
        ))
}

/// Explicit cycles name one full POC. With no MSB, an LSB must identify a
/// unique retained picture, which may be many cycles older than this picture.
fn long_term_poc(info: &HevcPictureInfo, index: usize, dpb: &HevcPocDpb) -> Result<i32> {
    if info.delta_poc_msb_present_flag.get(index) == Some(&true) {
        return hevc::long_term_poc(info, index).ok_or(VkHevcDecodeError::BadParams(
            "invalid HEVC long-term picture order count cycle",
        ));
    }
    let bits = u32::from(info.params.log2_max_pic_order_cnt_lsb_minus4) + 4;
    if bits > 16 {
        return bad("invalid HEVC picture order count width");
    }
    let lsb = long_term_lsb_lt(info, index);
    let mut matches = dpb
        .slots
        .iter()
        .flatten()
        .filter(|held| held.poc.rem_euclid(1 << bits) == lsb);
    let first = matches
        .next()
        .ok_or(VkHevcDecodeError::MissingReference(lsb))?;
    if matches.next().is_some() {
        return bad("ambiguous HEVC long-term reference without an MSB cycle");
    }
    Ok(first.poc)
}

/// One `RefPicSetStCurrBefore`/`RefPicSetStCurrAfter`/`RefPicSetLtCurr` array
/// (`VkVideoDecodeH265PictureInfoKHR`, HEVC §8.3.2 steps 2–3): the DPB slot
/// index of each used-by-current POC in `pocs` (already used-filtered, in
/// signalled order), compacted — unused entries take no position — and padded
/// with `STD_VIDEO_H265_NO_REFERENCE_PICTURE` (0xFF). These are slot indices,
/// not bitmasks: FFmpeg's `vk_hevc_start_frame` fills them the same way
/// (0xFF-filled, then the DPB index of each `ST_CURR_BEF`/`ST_CURR_AFT`/
/// `LT_CURR` list entry). A used POC with no slot refuses
/// [`VkHevcDecodeError::MissingReference`], exactly as `HevcPocDpb::resolve`
/// refuses for the same picture; more than 8 used entries refuse `BadParams`
/// (FFmpeg errors "Too many reference frames" past the 8-entry arrays).
fn ref_pic_set_slots(dpb: &HevcPocDpb, pocs: impl Iterator<Item = Result<i32>>) -> Result<[u8; 8]> {
    let mut out = [0xFFu8; 8];
    for (count, poc) in pocs.enumerate() {
        if count >= out.len() {
            return bad(
                "HEVC used-by-current reference list exceeds the 8-entry StdVideo \
                 RefPicSet arrays",
            );
        }
        let poc = poc?;
        let slot = dpb
            .slot_of(poc)
            .ok_or(VkHevcDecodeError::MissingReference(poc))?;
        let slot = u8::try_from(slot).map_err(|_| {
            VkHevcDecodeError::BadParams(
                "HEVC DPB slot index does not fit the StdVideo slot arrays",
            )
        })?;
        if slot == 0xFF {
            return bad(
                "HEVC DPB slot index 0xFF collides with STD_VIDEO_H265_NO_REFERENCE_PICTURE",
            );
        }
        out[count] = slot;
    }
    Ok(out)
}

/// Builds the per-picture std info from its parsed slice header, resolving
/// the RefPicSet slot arrays against `dpb` (the POC table as of the
/// pre-`apply` state `decode_picture` resolves against, so listed slots are
/// the `pReferenceSlots` slot indices of this submit): full POC, its
/// slice-header bit count (SPS-flag sets count 0), and the
/// StCurrBefore/StCurrAfter/LtCurr slot arrays ([`ref_pic_set_slots`];
/// negatives/positives/long-term used entries each compacted in signalled
/// order). IDR pictures carry all-`NO_REFERENCE` arrays (§8.3.2 derives
/// empty lists for an IDR). `NumDeltaPocsOfRefRpsIdx` carries the referenced
/// SPS set's delta count only for a slice-signalled inter-predicted set
/// (FFmpeg's `vk_hevc_start_frame` does the same), and 0 for SPS sets and
/// slice-signalled non-predicted sets alike.
fn build_std_picture_info(
    info: &HevcPictureInfo,
    dpb: &HevcPocDpb,
) -> Result<StdVideoDecodeH265PictureInfo> {
    let set = &info.short_term_ref_pic_set;
    // IDR slice headers signal no `st_ref_pic_set` syntax at all, so the count
    // is 0 even when the resolved set is non-empty.
    let (num_bits, num_delta_ref) = if info.is_idr || info.short_term_ref_pic_set_sps_flag {
        (0, 0)
    } else if set.inter_ref_pic_set_prediction_flag {
        predicted_st_ref_pic_set_bits(info)?
    } else {
        (
            st_ref_pic_set_bits(set, info.params.num_short_term_ref_pic_sets > 0)?,
            0,
        )
    };
    let (before, after, lt_curr) = if info.is_idr {
        ([0xFFu8; 8], [0xFFu8; 8], [0xFFu8; 8])
    } else {
        (
            ref_pic_set_slots(
                dpb,
                set.delta_poc_s0
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| set.used_by_curr_pic_s0.get(*index) == Some(&true))
                    .map(|(_, &delta)| short_term_poc(info, delta)),
            )?,
            ref_pic_set_slots(
                dpb,
                set.delta_poc_s1
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| set.used_by_curr_pic_s1.get(*index) == Some(&true))
                    .map(|(_, &delta)| short_term_poc(info, delta)),
            )?,
            ref_pic_set_slots(
                dpb,
                (0..usize::from(info.num_long_term_sps) + usize::from(info.num_long_term_pics))
                    .filter(|&index| long_term_used(info, index))
                    .map(|index| long_term_poc(info, index, dpb)),
            )?,
        )
    };
    let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeH265PictureInfoFlags>() };
    flags.set_IrapPicFlag(u32::from(info.is_irap));
    flags.set_IdrPicFlag(u32::from(info.is_idr));
    flags.set_IsReference(u32::from(info.is_reference));
    flags.set_short_term_ref_pic_set_sps_flag(u32::from(info.short_term_ref_pic_set_sps_flag));
    Ok(StdVideoDecodeH265PictureInfo {
        flags,
        sps_video_parameter_set_id: info.params.video_parameter_set_id,
        pps_seq_parameter_set_id: info.params.sps_id,
        pps_pic_parameter_set_id: info.params.pps_id,
        NumDeltaPocsOfRefRpsIdx: u8::try_from(num_delta_ref)
            .map_err(|_| VkHevcDecodeError::Overflow)?,
        PicOrderCntVal: info.poc,
        NumBitsForSTRefPicSetInSlice: u16::try_from(num_bits)
            .map_err(|_| VkHevcDecodeError::Overflow)?,
        reserved: 0,
        RefPicSetStCurrBefore: before,
        RefPicSetStCurrAfter: after,
        RefPicSetLtCurr: lt_curr,
    })
}

/// Whether a decoded picture may be presented: `pic_output_flag` clear
/// pictures decode (and may serve as references) but must never be queued
/// for output. Pure so the policy is unit-testable without a live session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputDisposition {
    Present,
    DecodeOnly,
}

fn output_disposition(info: &HevcPictureInfo) -> OutputDisposition {
    if info.pic_output_flag {
        OutputDisposition::Present
    } else {
        OutputDisposition::DecodeOnly
    }
}

/// One resolved reference for a submit: the POC-table slot, its POC, and whether the
/// picture is in the slice header's long-term set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PocRef {
    pub slot: usize,
    pub poc: i32,
    pub long_term: bool,
}

/// Deduplicates resolved references by slot, preserving first-seen order and
/// merging the long-term mark: a slot that is both a short-term and a
/// long-term reference keeps one entry with `long_term` set, instead of
/// dropping the long-term meaning of the later entry.
fn dedup_references(refs: &[PocRef]) -> Vec<PocRef> {
    let mut out: Vec<PocRef> = Vec::with_capacity(refs.len());
    for reference in refs {
        if let Some(seen) = out.iter_mut().find(|seen| seen.slot == reference.slot) {
            seen.long_term |= reference.long_term;
        } else {
            out.push(*reference);
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct PocSlot {
    poc: i32,
    /// Long-term while the active RPS still includes the picture.
    long_term: bool,
}

/// The HEVC software decoded-picture buffer: a fixed slot pool keyed by full POC
/// (HEVC has no frame numbers). References resolve from the picture's resolved
/// short-term RPS deltas (`poc + delta`) and its long-term entries ([`long_term_poc`]);
/// IDR clears every slot. Each step retires pictures absent from the current RPS.
/// A full set with no output slot reports [`VkHevcDecodeError::DpbExhausted`].
/// Pure data structure; slot indices map onto the session's DPB images.
#[derive(Clone, Debug)]
pub struct HevcPocDpb {
    slots: Vec<Option<PocSlot>>,
}

impl HevcPocDpb {
    /// A pool of `capacity` slots (the session's slot count, clamped to at least one).
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![None; capacity.max(1)],
        }
    }

    /// Total slots in the pool.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Occupied slots.
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// Whether the pool holds nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The slot holding `poc`, or `None`.
    pub fn slot_of(&self, poc: i32) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.is_some_and(|held| held.poc == poc))
    }

    /// Whether `poc` sits in a long-term pinned slot.
    pub fn is_long_term_pinned(&self, poc: i32) -> bool {
        self.slot_of(poc)
            .is_some_and(|index| self.slots[index].is_some_and(|held| held.long_term))
    }

    /// Resolves every used-by-current reference of `info` to its slot, in signalled
    /// order (short-term negatives, short-term positives, long-term). Read-only: a
    /// [`VkHevcDecodeError::MissingReference`] (or any error) leaves the table
    /// untouched, so the caller can drop the access unit without state damage.
    /// Unused RPS entries never need a slot.
    pub fn resolve(&self, info: &HevcPictureInfo) -> Result<Vec<PocRef>> {
        let mut refs = Vec::new();
        let set = &info.short_term_ref_pic_set;
        for (index, &delta) in set.delta_poc_s0.iter().enumerate() {
            let used = set.used_by_curr_pic_s0.get(index).copied().unwrap_or(false);
            if !used {
                continue;
            }
            let poc = short_term_poc(info, delta)?;
            let slot = self
                .slot_of(poc)
                .ok_or(VkHevcDecodeError::MissingReference(poc))?;
            refs.push(PocRef {
                slot,
                poc,
                long_term: false,
            });
        }
        for (index, &delta) in set.delta_poc_s1.iter().enumerate() {
            let used = set.used_by_curr_pic_s1.get(index).copied().unwrap_or(false);
            if !used {
                continue;
            }
            let poc = short_term_poc(info, delta)?;
            let slot = self
                .slot_of(poc)
                .ok_or(VkHevcDecodeError::MissingReference(poc))?;
            refs.push(PocRef {
                slot,
                poc,
                long_term: false,
            });
        }
        for index in 0..usize::from(info.num_long_term_sps) + usize::from(info.num_long_term_pics) {
            if !long_term_used(info, index) {
                continue;
            }
            let poc = long_term_poc(info, index, self)?;
            let slot = self
                .slot_of(poc)
                .ok_or(VkHevcDecodeError::MissingReference(poc))?;
            refs.push(PocRef {
                slot,
                poc,
                long_term: true,
            });
        }
        Ok(refs)
    }

    /// The reference picture set describes both the inputs to this decode
    /// and pictures retained for future frames. Only the former go to the
    /// driver. Stage the complete set here before changing any slot.
    pub fn apply(&mut self, info: &HevcPictureInfo, refs: &[PocRef]) -> Result<usize> {
        if !info.is_idr
            && let Some(existing) = self.slot_of(info.poc)
        {
            return Ok(existing);
        }
        // Vulkan opens at most 60 slots and D3D12 at most 16. Keep marking
        // local so a refused picture leaves the table unchanged.
        let mut marking = [None; 60];
        let Some(keep) = marking.get_mut(..self.slots.len()) else {
            return bad("HEVC picture buffer exceeds the supported slot count");
        };
        if !info.is_idr {
            for reference in refs {
                let Some(marking) = keep.get_mut(reference.slot) else {
                    return bad("HEVC reference slot outside the picture buffer");
                };
                *marking = Some(reference.long_term);
            }
            let set = &info.short_term_ref_pic_set;
            for (deltas, used) in [
                (&set.delta_poc_s0, &set.used_by_curr_pic_s0),
                (&set.delta_poc_s1, &set.used_by_curr_pic_s1),
            ] {
                for (i, &delta) in deltas.iter().enumerate() {
                    if used.get(i) != Some(&true)
                        && let Some(slot) = self.slot_of(short_term_poc(info, delta)?)
                    {
                        keep[slot] = Some(false);
                    }
                }
            }
            let count = usize::from(info.num_long_term_sps) + usize::from(info.num_long_term_pics);
            for index in 0..count {
                if long_term_used(info, index) {
                    continue;
                }
                let poc = match long_term_poc(info, index, self) {
                    Ok(poc) => poc,
                    Err(VkHevcDecodeError::MissingReference(_)) => continue,
                    Err(error) => return Err(error),
                };
                if let Some(slot) = self.slot_of(poc) {
                    keep[slot] = Some(true);
                }
            }
        }
        let target = keep
            .iter()
            .position(Option::is_none)
            .ok_or(VkHevcDecodeError::DpbExhausted)?;
        for (slot, &marking) in self.slots.iter_mut().zip(keep.iter()) {
            match marking {
                Some(long_term) => {
                    if let Some(held) = slot {
                        held.long_term = long_term;
                    }
                }
                None => *slot = None,
            }
        }
        self.slots[target] = Some(PocSlot {
            poc: info.poc,
            long_term: false,
        });
        Ok(target)
    }
}

/// The layout a pooled image enters at session open: DPB images are bound as
/// reference/setup slots, so they sit in `VIDEO_DECODE_DPB_KHR`; distinct output
/// images are decode destinations, so they sit in `VIDEO_DECODE_DST_KHR`.
fn pool_initial_layout(is_dpb: bool) -> vk::ImageLayout {
    if is_dpb {
        vk::ImageLayout::VIDEO_DECODE_DPB_KHR
    } else {
        vk::ImageLayout::VIDEO_DECODE_DST_KHR
    }
}

/// Whether the picked formats must refuse the open: the H.264 session's
/// optimal-tiling feature check (`vk_decode::Session::open_inner`), reused
/// verbatim through the shared predicates — the DPB format must carry
/// `VIDEO_DECODE_DPB|VIDEO_DECODE_OUTPUT` and the output format
/// `VIDEO_DECODE_OUTPUT`, because the distinct DPB/output images are created
/// with `VIDEO_DECODE_DPB|VIDEO_DECODE_DST` usage here.
fn format_features_refused(
    dpb_features: vk::FormatFeatureFlags,
    output_features: vk::FormatFeatureFlags,
) -> bool {
    !dpb_format_features_ok(dpb_features) || !output_format_features_ok(output_features)
}

/// The setup reference slot's std reference info for the current picture: ash's
/// `StdVideoDecodeH265ReferenceInfo` carries only the long-term/unused flags and
/// the full POC, so those are all a setup slot can (and must) supply. The setup
/// slot is always bound, so a picture the bitstream does not keep for reference
/// must reach the driver with `unused_for_reference` set (and the long-term
/// flag clear) instead of looking like a live reference.
fn build_setup_reference_info(
    poc: i32,
    used_for_long_term_reference: bool,
    unused_for_reference: bool,
) -> StdVideoDecodeH265ReferenceInfo {
    let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeH265ReferenceInfoFlags>() };
    flags.set_used_for_long_term_reference(u32::from(used_for_long_term_reference));
    flags.set_unused_for_reference(u32::from(unused_for_reference));
    StdVideoDecodeH265ReferenceInfo {
        flags,
        PicOrderCntVal: poc,
    }
}

/// The format/create/view-usage bundle one pooled picture image is made with
/// (keeps `make_picture_image` under clippy's argument limit without changing
/// any call-site semantics).
#[derive(Clone)]
struct PictureImageSpec {
    format: vk::Format,
    create_flags: vk::ImageCreateFlags,
    usage: vk::ImageUsageFlags,
    view_usage: vk::ImageUsageFlags,
    component_mapping: vk::ComponentMapping,
    array_layers: u32,
    sharing_mode: vk::SharingMode,
    shared_families: Arc<[u32]>,
}

/// A live native HEVC Vulkan Video decode session: the probe's chosen device/queue,
/// the video session + parameters, the DPB/output image pools, a ring of
/// command-buffer/fence/bitstream-buffer triples for fully-async submits, and one
/// timeline semaphore signalled per picture. Mirrors the H.264
/// `vk_decode::Session`'s shape and contracts (distinct output only, leased images
/// never reused while outstanding). Not thread-safe; in-order submits.
pub struct Session {
    instance: ash::Instance,
    /// Last-owner device destructor (see `vk_decode::DeviceGuard`): destroys an owned
    /// session's device+instance when its last `Arc` drops, after any surviving lease;
    /// a shared session's guard destroys nothing (the lender owns the device).
    device_guard: Arc<DeviceGuard>,
    /// The shared device's queue lock (`*mut SDL_Mutex`); null for an owned session.
    queue_lock: *mut std::ffi::c_void,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    /// Kept for shape parity with the H.264 session (whose verify copy submits here);
    /// the HEVC verify copy submits on the decode queue (see `copy_plane0_to_host`).
    #[allow(dead_code)]
    copy_queue: vk::Queue,
    #[allow(dead_code)]
    copy_family: u32,
    video_queue: ash::khr::video_queue::DeviceFn,
    decode_queue: ash::khr::video_decode_queue::DeviceFn,
    video_session: vk::VideoSessionKHR,
    session_parameters: vk::VideoSessionParametersKHR,
    session_memory: Vec<vk::DeviceMemory>,
    semaphore: vk::Semaphore,
    /// Owning guard for `semaphore` (shared by every output slot): destroys it when the
    /// last slot drops, so `Drop` here never destroys it under a live lease.
    semaphore_guard: Arc<SemaphoreGuard>,
    signalled: u64,
    pool: vk::CommandPool,
    /// Synchronous auxiliary command buffer (session reset, pool transitions,
    /// the verification copy): fence-waited in place, never used for decodes.
    commands: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_commands: vk::CommandBuffer,
    /// The auxiliary path's fence (see `commands`), plus whether a submit on it is in flight.
    fence: vk::Fence,
    fence_in_flight: AtomicBool,
    /// The fully-async decode ring (see the H.264 session's): `decode_picture`
    /// acknowledges submits here without a per-picture CPU wait.
    ring: Vec<DecodeRingSlot>,
    /// In-flight accounting for `ring` (see `vk_decode::RingTracker`).
    tracker: RingTracker,
    /// DecodeOnly leases parked until the timeline counter passes their
    /// value: dropping one returns its output slot to the pool for the next
    /// decode, exactly when the synchronous timeline wait used to release it.
    pending_returns: std::collections::VecDeque<(u64, Arc<OutputLease>)>,
    dpb_images: Vec<PictureSlot>,
    /// Layered-DPB mode (see `vk_decode::layered_dpb_required`): the single DPB
    /// image's `arrayLayers` is the caps' `maxDpbSlots`.
    layered_dpb: bool,
    layered_array_layers: u32,
    /// The probed `VkComponentMapping`s of the DPB/output formats, applied to
    /// every picture view of that format (never assumed identity).
    dpb_component_mapping: vk::ComponentMapping,
    output_component_mapping: vk::ComponentMapping,
    /// Free output slots: taken by `decode_picture`, returned by the picture lease's
    /// drop. Leased slots are absent, so session teardown cannot destroy a picture a
    /// presenter still holds.
    output_pool: Arc<SlotPool>,
    /// This session's generation stamp (shared with the H.264 sessions' counter).
    generation: u64,
    mode: OutputMode,
    format: vk::Format,
    output_format: vk::Format,
    /// The format properties' must-include create flags plus mutable/extended usage.
    dpb_create_flags: vk::ImageCreateFlags,
    output_create_flags: vk::ImageCreateFlags,
    /// The mode's usage intersected with what the chosen formats actually support.
    dpb_usage_flags: vk::ImageUsageFlags,
    output_usage_flags: vk::ImageUsageFlags,
    coded: vk::Extent2D,
    display: (u32, u32),
    /// The probed `maxActiveReferencePictures`: a picture whose resolved used
    /// reference count exceeds it refuses instead of submitting over the cap.
    max_active_reference_pictures: u32,
    /// Open-time parameter-set identity; any same-id redefinition refuses.
    fingerprint: HevcSessionFingerprint,
    /// Pictures decoded with `pic_output_flag` clear (counted; see
    /// `decode_picture` for why their lease is still returned today).
    not_for_output: u64,
    poc_dpb: HevcPocDpb,
    /// Kept alive for the session: the SPS/PPS structs inside the video session point here.
    #[allow(dead_code)]
    std_params: Box<OwnedStdHevcParams>,
    /// The open-time bitstream buffer, moved into ring slot 0 at open (null
    /// handles afterwards; `Drop` skips nulls).
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
    bitstream_capacity: usize,
    min_bitstream_size_alignment: u64,
}

// SAFETY: a session is owned outright by one decoder at a time and moved only by
// ownership (never shared); its methods take `&mut self` for every submit, and the raw
// staging pointer is touched only by that owner. Moving it between threads therefore
// cannot race itself.
unsafe impl Send for Session {}

impl Session {
    /// Probes the loader's devices for HEVC Vulkan Video decode of `params` and opens a
    /// session on the first device that offers it (see `vk_decode::Session::open`).
    pub fn open(params: &HevcParams, bitstream_capacity: usize) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Owned)
    }

    /// Opens a session on the caller's shared device (see `vk_decode::Session::open_on_device`):
    /// the presenter on that device samples the leased output images in place.
    pub fn open_on_device(
        params: &HevcParams,
        bitstream_capacity: usize,
        shared: SharedDevice,
    ) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Shared(shared))
    }

    fn open_inner(
        params: &HevcParams,
        bitstream_capacity: usize,
        source: OpenSource,
    ) -> Result<Self> {
        let (coded, needed_dpb) = open_params(params)?;
        // Pure mirrors first: building the std params and the video profile
        // before any Vulkan handle exists means their `?` refusals leak
        // nothing (no instance, device, session or memory to clean up).
        let std_params = OwnedStdHevcParams::build(params)?;
        let (profile_base, mut usage_info, mut h265_profile) = video_profile_hevc(params)?;
        let fingerprint = session_fingerprint(params);
        // SAFETY: plain Vulkan calls on handles made here (an owned open) or lent by the
        // caller (a shared open, whose instance/device this function never destroys);
        // the returned Session's Drop frees everything it created, in creation order.
        unsafe {
            let owned = matches!(source, OpenSource::Owned);
            let (
                entry,
                instance,
                physical_devices,
                shared_device,
                video_family_hint,
                copy_family_hint,
                queue_lock,
                shared_get_instance_proc_addr,
                mut validation,
            ) = match source {
                OpenSource::Owned => {
                    let entry = ash::Entry::load().map_err(|e| {
                        VkHevcDecodeError::Unsupported(format!(
                            "the Vulkan loader cannot be loaded ({e})"
                        ))
                    })?;
                    let version = entry
                        .try_enumerate_instance_version()
                        .ok()
                        .flatten()
                        .unwrap_or(vk::API_VERSION_1_0);
                    if version < vk::API_VERSION_1_3 {
                        return unsupported(format!(
                            "the Vulkan loader supports API {}.{}, video decode submits need 1.3",
                            vk::api_version_major(version),
                            vk::api_version_minor(version)
                        ));
                    }
                    // Env-gated diagnostic (owned opens only, as in
                    // `vk_decode`/`vk_decode_av1`): enable VK_EXT_debug_utils
                    // when `NIGHTJAR_VK_VALIDATION=1` and the loader lists it,
                    // then install the shared messenger; the default path
                    // creates neither.
                    let validation_wanted = vk_validation_extension_listed(&entry);
                    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
                    let mut create_info = vk::InstanceCreateInfo::default().application_info(&app);
                    let validation_names = [ash::ext::debug_utils::NAME.as_ptr()];
                    if validation_wanted {
                        create_info = create_info.enabled_extension_names(&validation_names);
                    }
                    let instance = entry.create_instance(&create_info, None).map_err(|e| {
                        VkHevcDecodeError::Unsupported(format!(
                            "cannot create a Vulkan instance ({e})"
                        ))
                    })?;
                    let mut validation = validation_wanted
                        .then(|| ValidationDiagnostic::install(&entry, &instance))
                        .flatten();
                    let physical_devices = match instance.enumerate_physical_devices() {
                        Ok(devices) if !devices.is_empty() => devices,
                        Ok(_) => {
                            destroy_instance_with_validation(&instance, &mut validation);
                            return unsupported("the Vulkan loader lists no physical devices");
                        }
                        Err(e) => {
                            destroy_instance_with_validation(&instance, &mut validation);
                            return Err(VkHevcDecodeError::Vulkan(e));
                        }
                    };
                    (
                        Some(entry),
                        instance,
                        physical_devices,
                        None,
                        None,
                        None,
                        ptr::null_mut(),
                        None,
                        validation,
                    )
                }
                OpenSource::Shared(shared) => (
                    None,
                    shared.instance.clone(),
                    vec![shared.physical_device],
                    Some(shared.device.clone()),
                    shared.video_queue_family,
                    shared.copy_queue_family,
                    shared.queue_lock,
                    Some(shared.get_instance_proc_addr),
                    None,
                ),
            };
            let get_instance_proc_addr = entry.as_ref().map_or_else(
                || {
                    shared_get_instance_proc_addr
                        .expect("a shared open carries its instance loader")
                },
                |entry| entry.static_fn().get_instance_proc_addr,
            );
            let instance_fns = ash::khr::video_queue::InstanceFn::load(|name| {
                std::mem::transmute(get_instance_proc_addr(instance.handle(), name.as_ptr()))
            });
            // The probe: extensions, then an HEVC decode queue family, then caps.
            // This one profile chain serves the probe, the video session and
            // every picture image's `VkVideoProfileListInfoKHR`
            // (VUID-VkImageCreateInfo-usage-04815).
            let profile = profile_base
                .push_next(&mut usage_info)
                .push_next(&mut h265_profile);
            let mut chosen: Option<(
                vk::PhysicalDevice,
                Probe,
                vk::VideoFormatPropertiesKHR<'static>,
                vk::VideoFormatPropertiesKHR<'static>,
                OutputMode,
                u32,
                vk::Extent2D,
            )> = None;
            let mut first_refusal: Option<String> = None;
            for physical in physical_devices {
                let probed = match probe_device_general(
                    &instance,
                    &instance_fns,
                    physical,
                    &profile,
                    vk::VideoCodecOperationFlagsKHR::DECODE_H265,
                    c"VK_KHR_video_decode_h265",
                    &coded,
                ) {
                    Ok(Some(found)) => found,
                    Ok(None) => continue,
                    Err(e) => {
                        eprintln!("nightjar vk_decode_hevc probe: {e}");
                        if first_refusal.is_none() {
                            first_refusal = Some(e.to_string());
                        }
                        continue;
                    }
                };
                let (family, probe) = probed;
                eprintln!("nightjar vk_decode_hevc probe: {}", probe.describe());
                // The probed caps gate this device before any format query:
                // the granularity-rounded coded extent must fit [min, max],
                // the SPS PTL level must fit the codec segment's max level,
                // and the SPS DPB need must fit slots and active limits.
                let Some(session_coded) =
                    hevc_session_extent(coded, probe.min_coded, probe.max_coded, probe.granularity)
                else {
                    eprintln!(
                        "nightjar vk_decode_hevc probe: {} cannot take coded extent \
                         {}x{} at granularity {}x{} within {}x{}..{}x{}",
                        probe.device_name,
                        coded.width,
                        coded.height,
                        probe.granularity.width,
                        probe.granularity.height,
                        probe.min_coded.width,
                        probe.min_coded.height,
                        probe.max_coded.width,
                        probe.max_coded.height
                    );
                    if first_refusal.is_none() {
                        first_refusal = Some(format!(
                            "{:?} cannot take the HEVC coded extent {}x{} at its \
                             picture-access granularity within its probed range",
                            probe.device_name, coded.width, coded.height
                        ));
                    }
                    continue;
                };
                if sps_level_exceeds(
                    params.profile_tier_level.general_level_idc,
                    probe.codec_max_level_idc,
                ) {
                    eprintln!(
                        "nightjar vk_decode_hevc probe: {} codec max level {} is below \
                         the SPS PTL level {}",
                        probe.device_name,
                        probe.codec_max_level_idc,
                        params.profile_tier_level.general_level_idc
                    );
                    if first_refusal.is_none() {
                        first_refusal = Some(format!(
                            "{:?} codec max level {} is below the SPS PTL level {}",
                            probe.device_name,
                            probe.codec_max_level_idc,
                            params.profile_tier_level.general_level_idc
                        ));
                    }
                    continue;
                }
                if let Some(why) = dpb_need_refusal(
                    needed_dpb,
                    probe.max_dpb_slots,
                    probe.max_active_reference_pictures,
                ) {
                    eprintln!(
                        "nightjar vk_decode_hevc probe: {} refused: {why} \
                         (SPS need {needed_dpb}, max_dpb_slots={}, \
                         max_active_reference_pictures={})",
                        probe.device_name, probe.max_dpb_slots, probe.max_active_reference_pictures
                    );
                    if first_refusal.is_none() {
                        first_refusal = Some(format!("{:?}: {why}", probe.device_name));
                    }
                    continue;
                }
                let found = match probe_formats_for_profile(
                    &instance,
                    &instance_fns,
                    physical,
                    &profile,
                    probe.decode_flags,
                ) {
                    Ok(Some(found)) => found,
                    Ok(None) => {
                        eprintln!(
                            "nightjar vk_decode_hevc probe: no picture format for {} on {:?}",
                            probe.describe(),
                            probe.device_name
                        );
                        continue;
                    }
                    Err(e) => {
                        eprintln!("nightjar vk_decode_hevc probe: format query failed: {e}");
                        if first_refusal.is_none() {
                            first_refusal = Some(e.to_string());
                        }
                        continue;
                    }
                };
                let (dpb_props, output_props, mode) = found;
                chosen = Some((
                    physical,
                    probe,
                    dpb_props,
                    output_props,
                    mode,
                    family,
                    session_coded,
                ));
                break;
            }
            let Some((physical, probe, dpb_props, output_props, mode, queue_family, session_coded)) =
                chosen
            else {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return match first_refusal {
                    Some(why) => unsupported(why),
                    None => unsupported(
                        "no Vulkan device offers VK_KHR_video_decode_queue + \
                         VK_KHR_video_decode_h265 with an HEVC decode queue family \
                         (see the probe lines above for each device's caps)",
                    ),
                };
            };
            if let Some(wanted) = video_family_hint
                && wanted != queue_family
            {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(format!(
                    "the shared device's video queue family {wanted} does not decode HEVC \
                     (the probe found family {queue_family} on {:?})",
                    probe.device_name
                ));
            }
            // Distinct output only, exactly as the H.264 session: coincident DPB output
            // cannot be leased without overwriting a shown picture.
            if mode == OutputMode::Coincide {
                eprintln!(
                    "nightjar vk_decode_hevc probe: {} offers only DPB-and-output coincide, \
                     which leased output cannot use (see the probe line above)",
                    probe.device_name
                );
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(
                    "the device offers only DPB-and-output coincide; leased presentation \
                     needs distinct output images",
                );
            }
            let copy_family = copy_family_hint
                .unwrap_or_else(|| copy_queue_family(&instance, physical, queue_family));
            let (device, video_queue, decode_queue, queue, copy_queue) = if owned {
                let priority = [1.0f32];
                let mut queues: Vec<vk::DeviceQueueCreateInfo> = vec![
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(queue_family)
                        .queue_priorities(&priority),
                ];
                if copy_family != queue_family {
                    queues.push(
                        vk::DeviceQueueCreateInfo::default()
                            .queue_family_index(copy_family)
                            .queue_priorities(&priority),
                    );
                }
                let mut features12 =
                    vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
                let mut features13 =
                    vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
                let extension_names: Vec<*const std::ffi::c_char> =
                    EXTENSIONS_HEVC.iter().map(|name| name.as_ptr()).collect();
                let create = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&extension_names)
                    .push_next(&mut features12)
                    .push_next(&mut features13);
                let device = match instance.create_device(physical, &create, None) {
                    Ok(device) => device,
                    Err(e) => {
                        destroy_instance_with_validation(&instance, &mut validation);
                        return unsupported(format!(
                            "cannot create the video decode device on {:?} ({e}); \
                             caps were: {}",
                            probe.device_name,
                            probe.describe()
                        ));
                    }
                };
                let load_device_fn = |name: &CStr| {
                    std::mem::transmute(
                        instance.get_device_proc_addr(device.handle(), name.as_ptr()),
                    )
                };
                let video_queue = ash::khr::video_queue::DeviceFn::load(load_device_fn);
                let decode_load = |name: &CStr| {
                    std::mem::transmute(
                        instance.get_device_proc_addr(device.handle(), name.as_ptr()),
                    )
                };
                let decode_queue = ash::khr::video_decode_queue::DeviceFn::load(decode_load);
                let queue = device.get_device_queue(queue_family, 0);
                let copy_queue = device.get_device_queue(copy_family, 0);
                (device, video_queue, decode_queue, queue, copy_queue)
            } else {
                let device = shared_device.expect("a shared open carries its device");
                let load = |name: &CStr| {
                    std::mem::transmute(
                        instance.get_device_proc_addr(device.handle(), name.as_ptr()),
                    )
                };
                let video_queue = ash::khr::video_queue::DeviceFn::load(load);
                let decode_load = |name: &CStr| {
                    std::mem::transmute(
                        instance.get_device_proc_addr(device.handle(), name.as_ptr()),
                    )
                };
                let decode_queue = ash::khr::video_decode_queue::DeviceFn::load(decode_load);
                // A null entry point means the shared device lacks the video extensions.
                let missing = [
                    (
                        "vkCreateVideoSessionKHR",
                        video_queue.create_video_session_khr as usize,
                    ),
                    (
                        "vkCreateVideoSessionParametersKHR",
                        video_queue.create_video_session_parameters_khr as usize,
                    ),
                    (
                        "vkCmdDecodeVideoKHR",
                        decode_queue.cmd_decode_video_khr as usize,
                    ),
                ]
                .iter()
                .find(|(_, address)| *address == 0)
                .map(|(name, _)| *name);
                if let Some(name) = missing {
                    return unsupported(format!(
                        "the shared Vulkan device was not created with the video decode \
                         extensions ({name} has no entry point); caps were: {}",
                        probe.describe()
                    ));
                }
                let queue = device.get_device_queue(queue_family, 0);
                let copy_queue = device.get_device_queue(copy_family, 0);
                (device, video_queue, decode_queue, queue, copy_queue)
            };
            let mem_props = instance.get_physical_device_memory_properties(physical);
            // The device guard exists from the moment the device does: every
            // failure path below drops it last (after destroying anything
            // built on the device), so an owned instance/device can never
            // leak between device creation and session construction. A
            // shared session's guard destroys nothing (the lender owns it);
            // the guard also carries the env-gated validation diagnostic
            // (owned opens only), destroyed before the instance.
            let device_guard = Arc::new(DeviceGuard::new(
                entry,
                owned.then(|| instance.clone()),
                device.clone(),
                if owned {
                    DeviceOwnership::Owned
                } else {
                    DeviceOwnership::Shared
                },
                validation,
            ));
            // Format features of the picked formats: the open refuses
            // visibly when they lack the decode features the distinct
            // DPB/output images are created with (the H.264 check in
            // `vk_decode::Session::open_inner`, via the shared predicates);
            // STORAGE joins the output image usage only when the features
            // allow it (FFmpeg sets it on its output usage).
            // SAFETY: `physical` belongs to `instance`.
            let dpb_features = format_optimal_features(&instance, physical, dpb_props.format);
            let output_features = format_optimal_features(&instance, physical, output_props.format);
            if format_features_refused(dpb_features, output_features) {
                drop(device_guard);
                return unsupported(format!(
                    "picked picture formats lack the required optimal-tiling decode features \
                     (dpb 0x{:x} must carry VIDEO_DECODE_DPB|VIDEO_DECODE_OUTPUT, output 0x{:x} \
                     must carry VIDEO_DECODE_OUTPUT); caps were: {}",
                    dpb_features.as_raw(),
                    output_features.as_raw(),
                    probe.describe()
                ));
            }
            // Bitstream staging capacity aligned up to the driver's size
            // alignment, so the padded `srcBufferRange` always fits the
            // allocation (see `vk_decode::Session::open_inner`); the device
            // guard is dropped (destroying an owned device+instance) on the
            // overflow path, like every other post-guard refusal here.
            let bitstream_capacity = match align_up_usize(
                bitstream_capacity,
                probe.min_bitstream_size_alignment as usize,
            ) {
                Some(capacity) => capacity,
                None => {
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Overflow);
                }
            };
            // Cap at 60: output images are slots + 2, so at most 62 images
            // reach the presenter's 64-image native texture cache, with
            // headroom under it (see vk_decode).
            let slots = needed_dpb.clamp(1, probe.max_dpb_slots.clamp(1, 60));
            // The session is created at the caps maxima (FFmpeg
            // `libavcodec/vulkan_decode.c:1359-1361` in master:
            // `maxCodedExtent`/`maxDpbSlots`/`maxActiveReferencePictures`
            // straight from `VkVideoCapabilitiesKHR`, see
            // `vk_decode::Session::open_inner`), while the picture pools
            // below stay sized to the stream (`slots`, `session_coded`) ÔÇö a
            // session created at stream size is exactly the shape some
            // drivers fault on at the first decode.
            let video_session = {
                let create = vk::VideoSessionCreateInfoKHR::default()
                    .queue_family_index(queue_family)
                    .video_profile(&profile)
                    .picture_format(output_props.format)
                    .max_coded_extent(probe.max_coded)
                    .reference_picture_format(dpb_props.format)
                    .max_dpb_slots(probe.max_dpb_slots)
                    .max_active_reference_pictures(probe.max_active_reference_pictures)
                    .std_header_version(&probe.std_header);
                let mut session = vk::VideoSessionKHR::null();
                let result = (video_queue.create_video_session_khr)(
                    device.handle(),
                    &create,
                    ptr::null(),
                    &mut session,
                );
                if result != vk::Result::SUCCESS {
                    drop(device_guard);
                    return unsupported(format!(
                        "vkCreateVideoSessionKHR refused ({result}); caps were: {}",
                        probe.describe()
                    ));
                }
                session
            };
            let session_parameters = {
                let add_info = vk::VideoDecodeH265SessionParametersAddInfoKHR::default()
                    .std_vp_ss(std_params.vps.as_slice())
                    .std_sp_ss(std::slice::from_ref(&std_params.sps))
                    .std_pp_ss(std::slice::from_ref(&std_params.pps));
                let mut h265_params = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default()
                    .max_std_vps_count(1)
                    .max_std_sps_count(1)
                    .max_std_pps_count(1)
                    .parameters_add_info(&add_info);
                let create = vk::VideoSessionParametersCreateInfoKHR::default()
                    .video_session(video_session)
                    .push_next(&mut h265_params);
                let mut parameters = vk::VideoSessionParametersKHR::null();
                let result = (video_queue.create_video_session_parameters_khr)(
                    device.handle(),
                    &create,
                    ptr::null(),
                    &mut parameters,
                );
                if result != vk::Result::SUCCESS {
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(result));
                }
                parameters
            };
            // Session memory: query, allocate HOST or DEVICE_LOCAL per requirement, bind.
            let mut memory_count = 0u32;
            let result = (video_queue.get_video_session_memory_requirements_khr)(
                device.handle(),
                video_session,
                &mut memory_count,
                ptr::null_mut(),
            );
            if result != vk::Result::SUCCESS {
                (video_queue.destroy_video_session_parameters_khr)(
                    device.handle(),
                    session_parameters,
                    ptr::null(),
                );
                (video_queue.destroy_video_session_khr)(
                    device.handle(),
                    video_session,
                    ptr::null(),
                );
                drop(device_guard);
                return Err(VkHevcDecodeError::Vulkan(result));
            }
            let mut requirements =
                vec![vk::VideoSessionMemoryRequirementsKHR::default(); memory_count as usize];
            let result = (video_queue.get_video_session_memory_requirements_khr)(
                device.handle(),
                video_session,
                &mut memory_count,
                requirements.as_mut_ptr(),
            );
            if result != vk::Result::SUCCESS {
                (video_queue.destroy_video_session_parameters_khr)(
                    device.handle(),
                    session_parameters,
                    ptr::null(),
                );
                (video_queue.destroy_video_session_khr)(
                    device.handle(),
                    video_session,
                    ptr::null(),
                );
                drop(device_guard);
                return Err(VkHevcDecodeError::Vulkan(result));
            }
            requirements.truncate(memory_count as usize);
            eprintln!(
                "nightjar vk_decode_hevc: {} video-session memory requirements (bind indices {:?}, sizes {:?})",
                requirements.len(),
                requirements
                    .iter()
                    .map(|r| r.memory_bind_index)
                    .collect::<Vec<_>>(),
                requirements
                    .iter()
                    .map(|r| r.memory_requirements.size)
                    .collect::<Vec<_>>()
            );
            let mut session_memory = Vec::new();
            let mut bind_failed: Option<vk::Result> = None;
            for requirement in &requirements {
                let memreq = requirement.memory_requirements;
                let Some(memory_type) = find_memory_type(
                    &mem_props,
                    memreq.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|| {
                    find_memory_type(
                        &mem_props,
                        memreq.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )
                }) else {
                    bind_failed = Some(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
                    break;
                };
                let allocated = device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(memreq.size)
                        .memory_type_index(memory_type),
                    None,
                );
                let memory = match allocated {
                    Ok(memory) => memory,
                    Err(e) => {
                        bind_failed = Some(e);
                        break;
                    }
                };
                let bind = vk::BindVideoSessionMemoryInfoKHR::default()
                    .memory_bind_index(requirement.memory_bind_index)
                    .memory(memory)
                    .memory_offset(0)
                    .memory_size(memreq.size);
                let result = (video_queue.bind_video_session_memory_khr)(
                    device.handle(),
                    video_session,
                    1,
                    &bind,
                );
                if result != vk::Result::SUCCESS {
                    bind_failed = Some(result);
                    device.free_memory(memory, None);
                    break;
                }
                session_memory.push(memory);
            }
            if let Some(result) = bind_failed {
                for memory in session_memory {
                    device.free_memory(memory, None);
                }
                (video_queue.destroy_video_session_parameters_khr)(
                    device.handle(),
                    session_parameters,
                    ptr::null(),
                );
                (video_queue.destroy_video_session_khr)(
                    device.handle(),
                    video_session,
                    ptr::null(),
                );
                drop(device_guard);
                return Err(VkHevcDecodeError::Vulkan(result));
            }
            // Timeline semaphore, command pools, fence. Every failure below
            // destroys what exists so far in reverse creation order and drops
            // the device guard last, so nothing leaks on a `?`-style return.
            let mut type_info =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let semaphore = match device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut type_info),
                None,
            ) {
                Ok(semaphore) => semaphore,
                Err(e) => {
                    for memory in session_memory {
                        device.free_memory(memory, None);
                    }
                    (video_queue.destroy_video_session_parameters_khr)(
                        device.handle(),
                        session_parameters,
                        ptr::null(),
                    );
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            let pool = match device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            ) {
                Ok(pool) => pool,
                Err(e) => {
                    device.destroy_semaphore(semaphore, None);
                    for memory in session_memory {
                        device.free_memory(memory, None);
                    }
                    (video_queue.destroy_video_session_parameters_khr)(
                        device.handle(),
                        session_parameters,
                        ptr::null(),
                    );
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            let commands = match device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(buffers) => buffers[0],
                Err(e) => {
                    device.destroy_command_pool(pool, None);
                    device.destroy_semaphore(semaphore, None);
                    for memory in session_memory {
                        device.free_memory(memory, None);
                    }
                    (video_queue.destroy_video_session_parameters_khr)(
                        device.handle(),
                        session_parameters,
                        ptr::null(),
                    );
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            let copy_pool = if copy_family == queue_family {
                pool
            } else {
                match device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(copy_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                ) {
                    Ok(copy_pool) => copy_pool,
                    Err(e) => {
                        device.free_command_buffers(pool, &[commands]);
                        device.destroy_command_pool(pool, None);
                        device.destroy_semaphore(semaphore, None);
                        for memory in session_memory {
                            device.free_memory(memory, None);
                        }
                        (video_queue.destroy_video_session_parameters_khr)(
                            device.handle(),
                            session_parameters,
                            ptr::null(),
                        );
                        (video_queue.destroy_video_session_khr)(
                            device.handle(),
                            video_session,
                            ptr::null(),
                        );
                        drop(device_guard);
                        return Err(VkHevcDecodeError::Vulkan(e));
                    }
                }
            };
            let copy_commands = match device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(copy_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(buffers) => buffers[0],
                Err(e) => {
                    device.free_command_buffers(pool, &[commands]);
                    if copy_pool != pool {
                        device.destroy_command_pool(copy_pool, None);
                    }
                    device.destroy_command_pool(pool, None);
                    device.destroy_semaphore(semaphore, None);
                    for memory in session_memory {
                        device.free_memory(memory, None);
                    }
                    (video_queue.destroy_video_session_parameters_khr)(
                        device.handle(),
                        session_parameters,
                        ptr::null(),
                    );
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            let fence = match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(fence) => fence,
                Err(e) => {
                    if copy_pool != pool {
                        device.free_command_buffers(copy_pool, &[copy_commands]);
                        device.destroy_command_pool(copy_pool, None);
                    } else {
                        device.free_command_buffers(pool, &[copy_commands]);
                    }
                    device.free_command_buffers(pool, &[commands]);
                    device.destroy_command_pool(pool, None);
                    device.destroy_semaphore(semaphore, None);
                    for memory in session_memory {
                        device.free_memory(memory, None);
                    }
                    (video_queue.destroy_video_session_parameters_khr)(
                        device.handle(),
                        session_parameters,
                        ptr::null(),
                    );
                    (video_queue.destroy_video_session_khr)(
                        device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    drop(device_guard);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            // Bitstream staging buffer (host-visible; packed AU slices land here).
            let (bitstream_buffer, bitstream_memory, bitstream_mapped) =
                match make_bitstream_buffer(&device, &mem_props, bitstream_capacity) {
                    Ok(buffer) => buffer,
                    Err(e) => {
                        device.destroy_fence(fence, None);
                        if copy_pool != pool {
                            device.free_command_buffers(copy_pool, &[copy_commands]);
                            device.destroy_command_pool(copy_pool, None);
                        } else {
                            device.free_command_buffers(pool, &[copy_commands]);
                        }
                        device.free_command_buffers(pool, &[commands]);
                        device.destroy_command_pool(pool, None);
                        device.destroy_semaphore(semaphore, None);
                        for memory in session_memory {
                            device.free_memory(memory, None);
                        }
                        (video_queue.destroy_video_session_parameters_khr)(
                            device.handle(),
                            session_parameters,
                            ptr::null(),
                        );
                        (video_queue.destroy_video_session_khr)(
                            device.handle(),
                            video_session,
                            ptr::null(),
                        );
                        drop(device_guard);
                        return Err(e.into());
                    }
                };
            // Ownership transfer happened at device creation (see the guard
            // above); the session takes that same guard Arc, and output slots
            // share the semaphore guard built from it.
            let semaphore_guard =
                Arc::new(SemaphoreGuard::new(semaphore, Arc::clone(&device_guard)));
            let mut session = Self {
                instance,
                device_guard,
                queue_lock,
                physical_device: physical,
                device,
                queue,
                queue_family,
                copy_queue,
                copy_family,
                video_queue,
                decode_queue,
                video_session,
                session_parameters,
                session_memory,
                semaphore,
                semaphore_guard,
                signalled: 0,
                pool,
                commands,
                copy_pool,
                copy_commands,
                fence,
                fence_in_flight: AtomicBool::new(false),
                ring: Vec::new(),
                tracker: RingTracker::new(),
                pending_returns: std::collections::VecDeque::new(),
                dpb_images: Vec::new(),
                layered_dpb: layered_dpb_required(probe.capability_flags, probe.decode_flags),
                layered_array_layers: probe.max_dpb_slots,
                dpb_component_mapping: dpb_props.component_mapping,
                output_component_mapping: output_props.component_mapping,
                output_pool: Arc::new(FreeList::new(Vec::new())),
                generation: next_session_generation(),
                mode,
                format: dpb_props.format,
                output_format: output_props.format,
                // Reference images are never viewed in another format: only the
                // probed must-include flags (FFmpeg likewise leaves DPB-only images
                // without MUTABLE_FORMAT/EXTENDED_USAGE).
                dpb_create_flags: dpb_props.image_create_flags,
                output_create_flags: output_props.image_create_flags
                    | vk::ImageCreateFlags::MUTABLE_FORMAT
                    | vk::ImageCreateFlags::EXTENDED_USAGE,
                // Distinct DPB images are reference slots *and* the setup-slot
                // reconstruction target, so they carry DPB|DST (the format
                // itself was probed with the DPB usage alone, because a
                // combined DPB|DST usage query is refused by some drivers ÔÇö
                // see `vk_decode::probe_formats_for_profile`).
                dpb_usage_flags: match mode {
                    OutputMode::Distinct => {
                        vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                            | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                    }
                    // Coincide images are also the output and presented picture.
                    OutputMode::Coincide => {
                        dpb_props.image_usage_flags
                            & (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                                | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::SAMPLED)
                    }
                },
                output_usage_flags: output_usage_with_storage(
                    output_props.image_usage_flags
                        & (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::SAMPLED),
                    output_features,
                ),
                coded: session_coded,
                display: (params.display_width, params.display_height),
                max_active_reference_pictures: probe.max_active_reference_pictures,
                fingerprint,
                not_for_output: 0,
                // Capacity is the session slot count, so POC-table slots and image-pool
                // slots always agree (a driver advertising fewer slots than the SPS
                // needs must not index past the pools; overflow is a typed exhaustion).
                poc_dpb: HevcPocDpb::new(slots as usize),
                std_params,
                bitstream_buffer,
                bitstream_memory,
                bitstream_mapped,
                bitstream_capacity,
                min_bitstream_size_alignment: probe.min_bitstream_size_alignment.max(1),
            };
            // The async decode ring before the first-use reset (see the
            // H.264 session's open).
            session.open_decode_ring(&mem_props)?;
            // First-use reset on the decode queue before any decode (FFmpeg
            // `decode_reset`; see `vk_decode::Session::open_inner`).
            session.reset_video_session()?;
            session.make_picture_pools(slots, &mem_props, &probe, &profile)?;
            Ok(session)
        }
    }

    /// Allocates the DPB image pool (and the distinct output pool), transitions DPB
    /// images to `VIDEO_DECODE_DPB_KHR` and distinct output images to
    /// `VIDEO_DECODE_DST_KHR`, and logs the mode taken.
    fn make_picture_pools(
        &mut self,
        slots: u32,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        probe: &Probe,
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<()> {
        // A DPB image without the DPB usage would violate VUID 07245 at the first
        // reference bind; the probe guarantees the bit, this refuses visibly if not.
        if !self
            .dpb_usage_flags
            .contains(vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR)
        {
            return unsupported(
                "the probed DPB picture format does not report VIDEO_DECODE_DPB usage",
            );
        }
        // Reference/setup-slot views carry DPB|DST in both modes: the DPB bit
        // for the reference binding (VUID 07245), the DST bit because the
        // setup slot is the reconstruction target ÔÇö matching the DPB image
        // usage exactly (see `vk_decode::Session::make_picture_pools`).
        let dpb_view_usage =
            vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
        // SAFETY: handles made by this session; the transition is fenced and waited here.
        unsafe {
            let empty_families: Arc<[u32]> = Arc::from([]);
            let mut dpb_images = Vec::new();
            if self.is_layered() {
                // Layered DPB (FFmpeg `libavcodec/vulkan_decode.c:1410-1411,
                // 1415-1464` in master): ONE image with
                // `arrayLayers = maxDpbSlots` from caps and a single 2D-array
                // view; each slot's picture resource selects its layer via
                // `baseArrayLayer = slot`.
                dpb_images.push(self.make_picture_image(
                    PictureImageSpec {
                        format: self.format,
                        create_flags: self.dpb_create_flags,
                        usage: self.dpb_usage_flags,
                        view_usage: dpb_view_usage,
                        component_mapping: self.dpb_component_mapping,
                        array_layers: self.layered_array_layers,
                        sharing_mode: vk::SharingMode::EXCLUSIVE,
                        shared_families: Arc::clone(&empty_families),
                    },
                    mem_props,
                    profile,
                    None,
                )?);
            } else {
                for _ in 0..slots {
                    dpb_images.push(self.make_picture_image(
                        PictureImageSpec {
                            format: self.format,
                            create_flags: self.dpb_create_flags,
                            usage: self.dpb_usage_flags,
                            view_usage: dpb_view_usage,
                            component_mapping: self.dpb_component_mapping,
                            array_layers: 1,
                            sharing_mode: vk::SharingMode::EXCLUSIVE,
                            shared_families: Arc::clone(&empty_families),
                        },
                        mem_props,
                        profile,
                        None,
                    )?);
                }
            }
            self.dpb_images = dpb_images;
            let mut output_handles: Vec<vk::Image> = Vec::new();
            if self.mode == OutputMode::Distinct {
                // Create distinct output images CONCURRENT over decode + copy +
                // graphics families when > 1 family exists (see
                // `vk_decode::Session::make_picture_pools`).
                let (output_sharing_mode, output_families_vec) = query_output_sharing_families(
                    &self.instance,
                    self.physical_device,
                    self.queue_family,
                    self.copy_family,
                );
                let output_families: Arc<[u32]> = Arc::from(output_families_vec);
                // Slots + 2: the presenter holds the shown frame while the next decodes.
                // Output slots enter the shared pool owning their image and the session
                // semaphore guard (see `vk_decode::Session::make_picture_pools`).
                let outputs = slots + 2;
                let mut output_slots: Vec<Arc<PictureSlot>> = Vec::new();
                for _ in 0..outputs {
                    output_slots.push(Arc::new(self.make_picture_image(
                        PictureImageSpec {
                            format: self.output_format,
                            create_flags: self.output_create_flags,
                            usage: self.output_usage_flags,
                            view_usage: vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR,
                            component_mapping: self.output_component_mapping,
                            array_layers: 1,
                            sharing_mode: output_sharing_mode,
                            shared_families: Arc::clone(&output_families),
                        },
                        mem_props,
                        profile,
                        Some(Arc::clone(&self.semaphore_guard)),
                    )?));
                }
                output_handles = output_slots.iter().map(|slot| slot.image).collect();
                self.output_pool = Arc::new(FreeList::new(output_slots));
            }
            eprintln!(
                "nightjar vk_decode_hevc: session open on {:?}: mode={} dpb_format={} \
                 output_format={} slots={} layered_dpb={} (array_layers={}) coded={}x{} \
                 dpb_mapping={} output_mapping={} caps: {}",
                probe.device_name,
                self.mode,
                self.format.as_raw(),
                self.output_format.as_raw(),
                slots,
                self.is_layered(),
                if self.is_layered() {
                    self.layered_array_layers
                } else {
                    1
                },
                self.coded.width,
                self.coded.height,
                describe_component_mapping(self.dpb_component_mapping),
                describe_component_mapping(self.output_component_mapping),
                probe.describe()
            );
            // UNDEFINED -> VIDEO_DECODE_DPB_KHR for DPB images (bound as reference /
            // setup slots) and UNDEFINED -> VIDEO_DECODE_DST_KHR for distinct output
            // images (bound as the decode destination), one fenced submit. DPB
            // images enter with READ|WRITE decode access (FFmpeg's eager
            // transition; see `vk_decode::Session::make_picture_pools`) ÔÇö never
            // WRITE-only.
            let layered = self.is_layered();
            let images: Vec<(vk::Image, bool)> = self
                .dpb_images
                .iter()
                .map(|slot| (slot.image, true))
                .chain(output_handles.iter().map(|&image| (image, false)))
                .collect();
            if !images.is_empty() {
                let barriers: Vec<_> = images
                    .iter()
                    .map(|&(image, is_dpb)| {
                        let range = if is_dpb && layered {
                            vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: vk::REMAINING_ARRAY_LAYERS,
                            }
                        } else {
                            color_range()
                        };
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::empty())
                            .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                            .dst_access_mask(if is_dpb {
                                vk::AccessFlags2::VIDEO_DECODE_READ_KHR
                                    | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                            } else {
                                vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                            })
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(pool_initial_layout(is_dpb))
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image)
                            .subresource_range(range)
                    })
                    .collect();
                let commands = self.commands;
                self.device
                    .reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
                self.device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                self.device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
                self.device.end_command_buffer(commands)?;
                let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
                let submit = vk::SubmitInfo2::default().command_buffer_infos(&buffers);
                self.submit_sync_fence(self.queue, submit)?;
            }
            Ok(())
        }
    }

    /// Creates one coded-size picture image (+ memory + whole-picture view) at `format`.
    /// `semaphore_guard` is the session timeline semaphore for output slots, `None` for
    /// session-owned DPB slots (see `vk_decode::Session::make_picture_image`).
    fn make_picture_image(
        &self,
        spec: PictureImageSpec,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        profile: &vk::VideoProfileInfoKHR<'_>,
        semaphore_guard: Option<Arc<SemaphoreGuard>>,
    ) -> Result<PictureSlot> {
        let PictureImageSpec {
            format,
            create_flags,
            usage,
            view_usage,
            component_mapping,
            array_layers,
            sharing_mode,
            shared_families,
        } = spec;
        debug_assert!(
            usage.contains(view_usage),
            "a picture view's usage is a subset of its image's"
        );
        debug_assert!(
            sharing_mode != vk::SharingMode::CONCURRENT || shared_families.len() > 1,
            "CONCURRENT images require > 1 unique queue family (VUID-VkImageCreateInfo-sharingMode-00942)"
        );
        // SAFETY: plain Vulkan calls on this session's device.
        unsafe {
            // Picture images must carry their video profile
            // (VUID-VkImageCreateInfo-usage-04815).
            let mut profile_list =
                vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(profile));
            let mut info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: self.coded.width,
                    height: self.coded.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(array_layers.max(1))
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(sharing_mode)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .flags(create_flags)
                .push_next(&mut profile_list);
            if sharing_mode == vk::SharingMode::CONCURRENT {
                info = info.queue_family_indices(&shared_families);
            }
            let image = self.device.create_image(&info, None)?;
            let requirements = self.device.get_image_memory_requirements(image);
            let Some(memory_type) = find_memory_type(
                mem_props,
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ) else {
                self.device.destroy_image(image, None);
                return unsupported("no DEVICE_LOCAL memory type for a picture image");
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    self.device.destroy_image(image, None);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(image, memory, 0) {
                self.device.free_memory(memory, None);
                self.device.destroy_image(image, None);
                return Err(VkHevcDecodeError::Vulkan(e));
            }
            // The view states the usage it is bound for: a reference slot's view must
            // carry VIDEO_DECODE_DPB (VUID 07245) and a decode destination's
            // VIDEO_DECODE_DST, independent of how a driver inherits usage from a
            // mutable/extended-usage image. The probed component mapping is applied
            // (never assumed identity); layered images get ONE 2D-array view over
            // all layers (see `vk_decode::Session::make_picture_image`).
            let mut view_usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
            let layered_view = array_layers > 1;
            let view_range = if layered_view {
                vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                }
            } else {
                color_range()
            };
            let view = self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(if layered_view {
                        vk::ImageViewType::TYPE_2D_ARRAY
                    } else {
                        vk::ImageViewType::TYPE_2D
                    })
                    .format(format)
                    .components(component_mapping)
                    .subresource_range(view_range)
                    .push_next(&mut view_usage_info),
                None,
            )?;
            Ok(PictureSlot {
                image,
                memory,
                view,
                semaphore_guard,
                device_guard: Arc::clone(&self.device_guard),
                sharing_mode,
                shared_families,
            })
        }
    }

    /// The mode this session decodes with, as decided by the probe.
    pub fn mode(&self) -> OutputMode {
        self.mode
    }

    /// This session's generation stamp, carried by every lease it hands out.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The session timeline semaphore every decode submit signals.
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// The logical device this session decodes on (its own, or the shared lender's).
    pub fn device_handle(&self) -> vk::Device {
        self.device.handle()
    }

    /// The decode queue family submits run on.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The whole-picture format DPB (and, in `Distinct` mode, output) images carry.
    pub fn picture_format(&self) -> vk::Format {
        self.format
    }

    /// The picture resource binding one pooled slot image for a decode submit.
    fn picture_resource(&self, slot: &PictureSlot) -> vk::VideoPictureResourceInfoKHR<'static> {
        vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(self.coded)
            .base_array_layer(0)
            .image_view_binding(slot.view)
    }

    /// Whether this session's DPB pool is the single layered image.
    fn is_layered(&self) -> bool {
        self.layered_dpb && self.mode == OutputMode::Distinct
    }

    /// The `(image, layer_count)` a DPB slot's barrier covers: the one layered
    /// image (all layers) in layered mode, the slot's own image otherwise.
    fn dpb_image_and_layers(&self, slot: usize) -> (vk::Image, u32) {
        if self.is_layered() {
            (self.dpb_images[0].image, vk::REMAINING_ARRAY_LAYERS)
        } else {
            (self.dpb_images[slot].image, 1)
        }
    }

    /// `(view, baseArrayLayer)` for DPB `slot`: the shared 2D-array view at
    /// the slot's layer in layered mode, the slot image's own view at layer 0
    /// in separate mode (FFmpeg `libavcodec/vulkan_h265.c` in master:
    /// `baseArrayLayer = layered_dpb ? slot : 0`).
    fn dpb_view_and_layer(&self, slot: usize) -> (vk::ImageView, u32) {
        if self.is_layered() {
            (self.dpb_images[0].view, slot as u32)
        } else {
            (self.dpb_images[slot].view, 0)
        }
    }

    /// The picture resource binding DPB `slot` for a decode submit.
    fn dpb_picture_resource(&self, slot: usize) -> vk::VideoPictureResourceInfoKHR<'static> {
        let (view, base_array_layer) = self.dpb_view_and_layer(slot);
        vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(self.coded)
            .base_array_layer(base_array_layer)
            .image_view_binding(view)
    }

    /// Decodes one access unit (`au` + its Phase-1 `info`) and acknowledges
    /// its submit on the async decode ring without waiting for the GPU (the
    /// lease's timeline value is the presenter's wait; see
    /// `begin_decode_submit`). Reference slots resolve by POC before the
    /// picture is placed; every derived quantity that can refuse (std picture
    /// info, reference resolution, packing) is built before the POC table
    /// mutates, and the output image is reserved before marking, so
    /// `PipelineFull`/`MissingReference` leave no trace.
    ///
    /// Returns `Ok(None)` for a picture the bitstream marks not-for-output
    /// (`pic_output_flag` clear): it was decoded and submitted as a
    /// reference exactly like a presented picture, but no lease is handed
    /// out — the lease is parked in `pending_returns` and dropped (returning
    /// its output slot to the pool) once the timeline counter passes its
    /// value — and the caller must not queue it for presentation.
    pub fn decode_picture(
        &mut self,
        au: &[u8],
        info: &HevcPictureInfo,
    ) -> Result<Option<DecodedPicture>> {
        // The fingerprint covers the ids and every field the session/images
        // were built from, so a same-id redefinition refuses too (see
        // `HevcSessionFingerprint`); checked by reference without cloning.
        self.fingerprint
            .verify(&info.params)
            .map_err(VkHevcDecodeError::ParameterChange)?;
        let std_picture = build_std_picture_info(info, &self.poc_dpb)?;
        let refs = self.poc_dpb.resolve(info)?;
        // Reference entries, deduplicated by slot (long-term marks merged),
        // short-term (signalled order) first, then long-term. Checked against
        // the probed active limit before anything mutates.
        let references = dedup_references(&refs);
        if references.len() as u32 > self.max_active_reference_pictures {
            return bad(
                "the picture's used reference count exceeds the device's probed \
                 max active reference pictures",
            );
        }
        // Validate packed + aligned bitstream size before claiming a ring slot, then pack
        // directly into host-visible staging memory with no intermediate heap allocation.
        let packed_len = annex_b_slices_len(au, info.slices.iter().map(|s| &s.nal_range))
            .ok_or(VkHevcDecodeError::Overflow)?;
        let padded = match padded_bitstream_size(
            packed_len,
            self.min_bitstream_size_alignment,
            self.bitstream_capacity,
        ) {
            Some(Ok(padded)) => padded,
            Some(Err(padded)) => {
                return unsupported(format!(
                    "access unit packs to {padded} bytes, over the {}-byte bitstream buffer",
                    self.bitstream_capacity
                ));
            }
            None => return Err(VkHevcDecodeError::Overflow),
        };
        // Claim the next ring slot before touching its bitstream buffer (see
        // the H.264 session): poll, and bounded-wait only at ring wrap.
        let ring_slot = self.begin_decode_submit()?;
        let slice_offsets = {
            // SAFETY: the staging buffer is `self.bitstream_capacity` bytes of host-visible,
            // coherent memory; `begin_decode_submit` above proved no GPU work reads this slot.
            let mut mapped = unsafe {
                MappedSlice::new(
                    self.ring[ring_slot].bitstream_mapped,
                    self.bitstream_capacity,
                )
            };
            let offsets = pack_hevc_slice_ranges(au, info, &mut mapped)?;
            mapped.zero_pad(padded);
            offsets
        };
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        // Take a free output slot before the POC table mutates (see
        // `vk_decode::Session::decode_picture`): any error below drops the lease,
        // which returns the slot to the pool.
        let Some(output_slot) = self.output_pool.take() else {
            return Err(VkHevcDecodeError::PipelineFull);
        };
        let lease = Arc::new(OutputLease::new(
            Arc::clone(&output_slot),
            self.signalled + 1,
            self.queue_family,
            self.output_format,
            self.generation,
            Arc::clone(&self.output_pool),
        ));
        let slot_index = self.poc_dpb.apply(info, &refs)?;
        let mut std_references: Vec<StdVideoDecodeH265ReferenceInfo> = Vec::new();
        let mut dpb_slot_infos: Vec<vk::VideoDecodeH265DpbSlotInfoKHR> = Vec::new();
        let mut resources = Vec::new();
        let mut slots = Vec::new();
        for reference in &references {
            resources.push(self.dpb_picture_resource(reference.slot));
        }
        for (index, reference) in references.iter().enumerate() {
            let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeH265ReferenceInfoFlags>() };
            flags.set_used_for_long_term_reference(u32::from(reference.long_term));
            flags.set_unused_for_reference(0);
            std_references.push(StdVideoDecodeH265ReferenceInfo {
                flags,
                PicOrderCntVal: reference.poc,
            });
            dpb_slot_infos.push(vk::VideoDecodeH265DpbSlotInfoKHR::default());
            slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(reference.slot as i32)
                    .picture_resource(&resources[index]),
            );
        }
        for (index, std_reference) in std_references.iter().enumerate() {
            dpb_slot_infos[index] =
                vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(std_reference);
        }
        let mut reference_slots = Vec::new();
        for (index, slot) in slots.iter().enumerate() {
            let mut chained = *slot;
            chained.p_next = ptr::from_ref(&dpb_slot_infos[index]).cast_mut().cast();
            reference_slots.push(chained);
        }
        let dpb_resource = self.dpb_picture_resource(slot_index);
        let output_resource = self.picture_resource(&output_slot);
        // `vkCmdDecodeVideoKHR` requires pSetupReferenceSlot whenever `maxDpbSlots > 0`,
        // even for a picture the bitstream does not mark as a reference (the slot then
        // serves only reconstruction), and always wants the reconstructed picture's
        // reference info chained. The slot is activated only when reference setup is
        // requested (is_reference).
        let setup_reference = build_setup_reference_info(
            info.poc,
            info.is_reference && self.poc_dpb.is_long_term_pinned(info.poc),
            !info.is_reference,
        );
        let setup_dpb_slot_info =
            vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(&setup_reference);
        let mut setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(slot_index as i32)
            .picture_resource(&dpb_resource);
        setup_slot.p_next = ptr::from_ref(&setup_dpb_slot_info).cast_mut().cast();
        // Bind the reconstructed picture's resource in the coding scope as an inactive
        // reference (slotIndex -1) unless already active (see the H.264 session); the
        // decode activates the DPB slot inside the scope.
        let mut begin_reference_slots = reference_slots.clone();
        if !begin_reference_slots
            .iter()
            .any(|slot| slot.slot_index == slot_index as i32)
        {
            let mut inactive = setup_slot;
            inactive.slot_index = -1;
            begin_reference_slots.push(inactive);
        }
        let output_image = lease.image();
        let mut h265_picture = vk::VideoDecodeH265PictureInfoKHR::default()
            .std_picture_info(&std_picture)
            .slice_segment_offsets(&slice_offsets);
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.ring[ring_slot].bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(padded as u64)
            .reference_slots(&reference_slots)
            .push_next(&mut h265_picture);
        decode_info.dst_picture_resource = output_resource;
        decode_info.p_setup_reference_slot = ptr::from_ref(&setup_slot);
        // Per-decode barrier images (FFmpeg `libavcodec/vulkan_decode.c:529-627`
        // in master): the setup DPB image, every reference DPB image, and the
        // distinct output image. Duplicates (the layered image, a slot that is
        // both setup and reference) are dropped inside `submit_decode`.
        let (setup_image, setup_layers) = self.dpb_image_and_layers(slot_index);
        let mut barrier_images: Vec<(vk::Image, bool, u32)> =
            vec![(setup_image, true, setup_layers)];
        for reference in &references {
            let (image, layers) = self.dpb_image_and_layers(reference.slot);
            barrier_images.push((image, true, layers));
        }
        barrier_images.push((output_slot.image, false, 1));
        self.submit_decode(
            ring_slot,
            &decode_info,
            &begin_reference_slots,
            &barrier_images,
        )?;
        let value = self.signalled + 1;
        self.signalled = value;
        // Acknowledged, not completed (see the H.264 session): confirmed at a
        // later submit entry by the ring fence.
        self.tracker.record_submit(value, ring_slot);
        if output_disposition(info) == OutputDisposition::DecodeOnly {
            // Decoded and submitted above (it may serve as a reference),
            // but the bitstream marks it not-for-output: count it, park the
            // lease until the timeline counter passes `value` (its slot
            // returns to the pool then, as the old post-wait drop did), and
            // hand back no picture.
            self.not_for_output += 1;
            eprintln!(
                "nightjar vk_decode_hevc: POC {} decoded with pic_output_flag \
                 clear (not-for-output #{})",
                info.poc, self.not_for_output
            );
            self.pending_returns.push_back((value, lease));
            return Ok(None);
        }
        Ok(Some(DecodedPicture {
            slot: slot_index,
            output_image,
            semaphore_value: value,
            lease,
        }))
    }

    /// Builds the async decode ring at open (see the H.264 session's).
    fn open_decode_ring(&mut self, mem_props: &vk::PhysicalDeviceMemoryProperties) -> Result<()> {
        let legacy = (
            std::mem::replace(&mut self.bitstream_buffer, vk::Buffer::null()),
            std::mem::replace(&mut self.bitstream_memory, vk::DeviceMemory::null()),
            std::mem::replace(&mut self.bitstream_mapped, ptr::null_mut()),
        );
        // SAFETY: this session's device/pool/mem_props pair; the returned
        // slots are freed by `Drop`.
        self.ring = unsafe {
            make_decode_ring(
                &self.device,
                self.pool,
                mem_props,
                self.bitstream_capacity,
                legacy,
            )
            .map_err(VkHevcDecodeError::from)?
        };
        Ok(())
    }

    /// Drops every parked DecodeOnly lease whose timeline value the semaphore
    /// counter has passed (`vkGetSemaphoreCounterValue`): dropping returns
    /// its output slot to the pool. A counter-query error (device loss
    /// included) is fatal.
    fn drain_pending_returns(&mut self) -> Result<()> {
        if self.pending_returns.is_empty() {
            return Ok(());
        }
        // SAFETY: plain Vulkan call on this session's timeline semaphore.
        let counter = unsafe { self.device.get_semaphore_counter_value(self.semaphore) }
            .map_err(VkHevcDecodeError::Vulkan)?;
        while let Some(&(value, _)) = self.pending_returns.front() {
            if value > counter {
                break;
            }
            let _ = self.pending_returns.pop_front();
        }
        Ok(())
    }

    /// Non-blocking health poll (submit entry): probes every outstanding ring
    /// fence, advances the confirmed count over the signalled prefix, and
    /// drains parked DecodeOnly leases the timeline counter has passed. A
    /// fence-status or counter error (device loss included) is fatal here, at
    /// most one ring-depth of frames after it happened.
    fn poll_ring(&mut self) -> Result<u64> {
        let slots = self.tracker.outstanding_slots();
        if !slots.is_empty() {
            let mut statuses = Vec::with_capacity(slots.len());
            for slot in slots {
                // SAFETY: plain Vulkan call on this session's ring fence.
                statuses.push(
                    unsafe { self.device.get_fence_status(self.ring[slot].fence) }
                        .map_err(VkHevcDecodeError::Vulkan)?,
                );
            }
            self.tracker.advance(&statuses);
        }
        self.drain_pending_returns()?;
        Ok(self.tracker.confirmed())
    }

    /// How many decodes the GPU has confirmed complete, after a non-blocking
    /// poll. Pipeline stall accounting keys off this, not submit returns.
    pub fn confirmed_decoded(&mut self) -> Result<u64> {
        self.poll_ring()
    }

    /// Bounded wait for one ring slot's fence (ring wrap / drain only). Never
    /// called under `queue_lock`.
    fn wait_ring_fence(&self, slot: usize) -> Result<()> {
        // SAFETY: plain Vulkan call on this session's ring fence.
        unsafe {
            match self.device.wait_for_fences(
                &[self.ring[slot].fence],
                true,
                WAIT.as_nanos() as u64,
            ) {
                Ok(()) => Ok(()),
                Err(vk::Result::TIMEOUT) => Err(VkHevcDecodeError::FenceTimeout),
                Err(e) => Err(VkHevcDecodeError::Vulkan(e)),
            }
        }
    }

    /// Submit-entry gate for one decode (see the H.264 session's): poll, then
    /// bounded-wait only at ring wrap. Returns the slot to record into.
    fn begin_decode_submit(&mut self) -> Result<usize> {
        self.poll_ring()?;
        while self.tracker.outstanding_len() >= DECODE_RING_DEPTH {
            let (_, slot) = self
                .tracker
                .front()
                .expect("a full ring has an oldest submit");
            self.wait_ring_fence(slot)?;
            self.poll_ring()?;
        }
        Ok(self.tracker.next_slot())
    }

    /// Bounded-wait every outstanding ring fence, then drain parked leases
    /// (the verification readback runs synchronously; see the H.264 session).
    fn drain_ring(&mut self) -> Result<()> {
        while let Some((_, slot)) = self.tracker.front() {
            self.wait_ring_fence(slot)?;
            self.tracker.advance(&[true]);
        }
        self.drain_pending_returns()
    }

    /// First-use reset (FFmpeg `decode_reset`,
    /// `libavcodec/vulkan_decode.c:404-406` in master): an empty coding scope
    /// (zero coded extent, no reference slots) with
    /// `VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR`, submitted on the decode queue
    /// and waited to completion before the first decode. A fresh session's
    /// first decode is the submit some drivers fault on; the reset puts the
    /// session into the state FFmpeg's working path starts from.
    fn reset_video_session(&mut self) -> Result<()> {
        // SAFETY: plain Vulkan calls on this session's handles.
        unsafe {
            let commands = self.commands;
            self.device
                .reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                commands,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let begin = vk::VideoBeginCodingInfoKHR::default()
                .video_session(self.video_session)
                .video_session_parameters(self.session_parameters);
            (self.video_queue.cmd_begin_video_coding_khr)(commands, &begin);
            let control = vk::VideoCodingControlInfoKHR::default()
                .flags(vk::VideoCodingControlFlagsKHR::RESET);
            (self.video_queue.cmd_control_video_coding_khr)(commands, &control);
            let end = vk::VideoEndCodingInfoKHR::default();
            (self.video_queue.cmd_end_video_coding_khr)(commands, &end);
            self.device.end_command_buffer(commands)?;
            let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
            let submit = vk::SubmitInfo2::default().command_buffer_infos(&buffers);
            self.submit_sync_fence(self.queue, submit)?;
            Ok(())
        }
    }

    /// Records barriers + begin/decode/end on ring `slot`'s command buffer
    /// and submits it, signalling the timeline semaphore one past
    /// [`Session::signalled`], without waiting for the fence (see the H.264
    /// session's). `barrier_images` are `(image, is_dpb, layer_count)`
    /// triples (`true` = DPB-role image); duplicates by image handle are
    /// dropped here.
    fn submit_decode(
        &mut self,
        slot: usize,
        decode_info: &vk::VideoDecodeInfoKHR<'_>,
        reference_slots: &[vk::VideoReferenceSlotInfoKHR<'_>],
        barrier_images: &[(vk::Image, bool, u32)],
    ) -> Result<()> {
        // SAFETY: plain Vulkan calls on this session's handles; the ring
        // slot was proven free by `begin_decode_submit` before staging.
        unsafe {
            let commands = self.ring[slot].commands;
            self.device
                .reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                commands,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // FFmpeg's per-decode synchronization
            // (`libavcodec/vulkan_decode.c:633-650` in master): one BY_REGION
            // pipeline barrier whose global memory barrier orders decode-stage
            // VIDEO_DECODE_WRITE -> VIDEO_DECODE_READ|WRITE across the DPB,
            // plus per-image barriers ÔÇö DPB images enter with READ|WRITE
            // access, the output image WRITE-only (FFmpeg `:530-549,558-577`).
            // Our pool images already sit in their role layouts (transitioned
            // at open), so oldLayout == newLayout and the barriers are pure
            // execution/memory dependencies, as FFmpeg's are after first use.
            let mem_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                .src_access_mask(vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                .dst_access_mask(
                    vk::AccessFlags2::VIDEO_DECODE_READ_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                );
            let mut seen: Vec<vk::Image> = Vec::new();
            let mut image_barriers: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();
            for &(image, is_dpb, layer_count) in barrier_images {
                if seen.contains(&image) {
                    continue;
                }
                seen.push(image);
                let layout = pool_initial_layout(is_dpb);
                image_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                        .src_access_mask(vk::AccessFlags2::empty())
                        .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                        .dst_access_mask(if is_dpb {
                            vk::AccessFlags2::VIDEO_DECODE_READ_KHR
                                | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        } else {
                            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        })
                        .old_layout(layout)
                        .new_layout(layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count,
                        }),
                );
            }
            self.device.cmd_pipeline_barrier2(
                commands,
                &vk::DependencyInfo::default()
                    .dependency_flags(vk::DependencyFlags::BY_REGION)
                    .memory_barriers(std::slice::from_ref(&mem_barrier))
                    .image_memory_barriers(&image_barriers),
            );
            let begin = vk::VideoBeginCodingInfoKHR::default()
                .video_session(self.video_session)
                .video_session_parameters(self.session_parameters)
                .reference_slots(reference_slots);
            (self.video_queue.cmd_begin_video_coding_khr)(commands, &begin);
            (self.decode_queue.cmd_decode_video_khr)(commands, decode_info);
            let end = vk::VideoEndCodingInfoKHR::default();
            (self.video_queue.cmd_end_video_coding_khr)(commands, &end);
            self.device.end_command_buffer(commands)?;
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.semaphore)
                .value(self.signalled + 1)
                .stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)];
            let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(&buffers)
                .signal_semaphore_infos(&signals);
            let fence = self.ring[slot].fence;
            self.device.reset_fences(&[fence])?;
            self.submit2(self.queue, &[submit], fence)?;
            Ok(())
        }
    }

    /// Submits on `queue` of this session's device, taking the shared device's queue lock
    /// around the submit when there is one (see `vk_decode::Session::submit2`).
    ///
    /// # Safety
    /// `queue` and `fence` must belong to this session's device, and `submits` must be
    /// submittable on `queue`.
    unsafe fn submit2(
        &self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        // SAFETY: Caller guarantees `queue`/`fence` belong to `self.device`; `queue_lock`
        // is the lender's SDL mutex (recursive) or null for an owned session.
        unsafe {
            if self.queue_lock.is_null() {
                self.device.queue_submit2(queue, submits, fence)?;
            } else {
                let lock = self.queue_lock.cast::<sdl3_sys::everything::SDL_Mutex>();
                sdl3_sys::everything::SDL_LockMutex(lock);
                let submitted = self.device.queue_submit2(queue, submits, fence);
                sdl3_sys::everything::SDL_UnlockMutex(lock);
                submitted?;
            }
            Ok(())
        }
    }

    /// Resets `self.fence`, submits `submit` on `queue`, tracks in-flight status, and waits
    /// on completion so `Drop` never blocks on an unsubmitted fence.
    unsafe fn submit_sync_fence(
        &self,
        queue: vk::Queue,
        submit: vk::SubmitInfo2<'_>,
    ) -> Result<()> {
        // SAFETY: Caller guarantees `queue` and `submit` are valid on `self.device`.
        unsafe {
            self.device.reset_fences(&[self.fence])?;
            self.fence_in_flight.store(false, Ordering::Release);
            self.submit2(queue, &[submit], self.fence)?;
            self.fence_in_flight.store(true, Ordering::Release);
            self.wait_fence()
        }
    }

    /// Waits for the submission fence (per-submit completion).
    fn wait_fence(&self) -> Result<()> {
        // SAFETY: plain Vulkan call on this session's fence.
        unsafe {
            match self
                .device
                .wait_for_fences(&[self.fence], true, WAIT.as_nanos() as u64)
            {
                Ok(()) => {
                    self.fence_in_flight.store(false, Ordering::Release);
                    Ok(())
                }
                Err(vk::Result::TIMEOUT) => Err(VkHevcDecodeError::FenceTimeout),
                Err(e) => Err(VkHevcDecodeError::Vulkan(e)),
            }
        }
    }

    /// Waits until the timeline semaphore reaches `value`.
    fn wait_timeline(&self, value: u64) -> Result<()> {
        // SAFETY: plain Vulkan call on this session's semaphore.
        unsafe {
            let semaphores = [self.semaphore];
            let values = [value];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            match self.device.wait_semaphores(&wait, WAIT.as_nanos() as u64) {
                Ok(()) => Ok(()),
                Err(vk::Result::TIMEOUT) => Err(VkHevcDecodeError::Timeout),
                Err(e) => Err(VkHevcDecodeError::Vulkan(e)),
            }
        }
    }

    /// Verification-only readback: copies plane 0 of `image` (a just-decoded output) into a
    /// host-visible linear image and returns its display rows tightly packed. The image is
    /// returned to the decode-destination layout before returning. When the copy queue is a
    /// different family than the decode queue, the release/acquire barrier pair runs around
    /// the copy (each half on its own queue, fenced in between). On a mid-sequence error
    /// after the image has left `VIDEO_DECODE_DST_KHR`, the hand-off is best-effort
    /// reversed from the last completed step before the original error propagates; a
    /// failure after submit leaves whether its barrier executed ambiguous, so callers
    /// must still treat a readback error as fatal for the session. Rows are
    /// `display_width * plane0_bytes_per_sample(output_format)` bytes: 1-byte samples for
    /// 8-bit, 2-byte (16-bit, samples in the high bits) for 10-bit — the layout an FFmpeg
    /// P010 software plane 0 has in memory, rows tight here, linesize-padded there.
    pub fn copy_plane0_to_host(&mut self, image: vk::Image) -> Result<Vec<u8>> {
        // Synchronous readback drains the async ring first (see the H.264
        // session): the copy races nothing still decoding, and parked
        // DecodeOnly leases return before the copy reuses output slots.
        self.drain_ring()?;
        let (width, height) = (self.coded.width, self.coded.height);
        let (display_width, display_height) = (self.display.0 as usize, self.display.1 as usize);
        let sample_bytes = plane0_bytes_per_sample(self.output_format);
        let same_family = self.copy_family == self.queue_family;
        // SAFETY: plain Vulkan calls on this session's device; every submit is fenced.
        unsafe {
            let staging = self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(plane0_staging_format(self.output_format))
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::LINEAR)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            // Image first, then its bound memory (as `PictureSlot::drop` does):
            // freeing the memory under a live image is invalid.
            let cleanup =
                |device: &ash::Device, staging: vk::Image, memory: Option<vk::DeviceMemory>| {
                    device.destroy_image(staging, None);
                    if let Some(memory) = memory {
                        device.free_memory(memory, None);
                    }
                };
            let requirements = self.device.get_image_memory_requirements(staging);
            let mem_props = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            let Some(memory_type) = find_memory_type(
                &mem_props,
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .or_else(|| {
                find_memory_type(
                    &mem_props,
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE,
                )
            }) else {
                cleanup(&self.device, staging, None);
                return unsupported("no host-visible memory type for the verify staging image");
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    cleanup(&self.device, staging, None);
                    return Err(VkHevcDecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(staging, memory, 0) {
                cleanup(&self.device, staging, Some(memory));
                return Err(VkHevcDecodeError::Vulkan(e));
            }
            let plane0 = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::PLANE_0,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let barrier = |img: vk::Image,
                           range: vk::ImageSubresourceRange,
                           src_stage: vk::PipelineStageFlags2,
                           src_access: vk::AccessFlags2,
                           dst_stage: vk::PipelineStageFlags2,
                           dst_access: vk::AccessFlags2,
                           old_layout: vk::ImageLayout,
                           new_layout: vk::ImageLayout,
                           src_family: u32,
                           dst_family: u32| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(src_family)
                    .dst_queue_family_index(dst_family)
                    .image(img)
                    .subresource_range(range)
            };
            let ignored = vk::QUEUE_FAMILY_IGNORED;
            let run = |commands: vk::CommandBuffer,
                       queue: vk::Queue,
                       barriers: &[vk::ImageMemoryBarrier2<'_>],
                       copy: Option<vk::ImageCopy>| {
                let device = &self.device;
                device.reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
                device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                if !barriers.is_empty() {
                    device.cmd_pipeline_barrier2(
                        commands,
                        &vk::DependencyInfo::default().image_memory_barriers(barriers),
                    );
                }
                if let Some(copy) = copy {
                    device.cmd_copy_image(
                        commands,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        staging,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[copy],
                    );
                }
                device.end_command_buffer(commands)?;
                let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
                let submit = vk::SubmitInfo2::default().command_buffer_infos(&buffers);
                self.submit_sync_fence(queue, submit)
            };
            let copy = vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
            };
            let staging_barrier = |old: vk::ImageLayout, new: vk::ImageLayout| {
                barrier(
                    staging,
                    color_range(),
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::empty(),
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    old,
                    new,
                    ignored,
                    ignored,
                )
            };
            // Output images are CONCURRENT over `[queue_family, copy_family, ...]`
            // whenever `copy_family != queue_family` (and EXCLUSIVE when they match),
            // and `drain_ring()` above already fence-waited every decode submit on
            // the host: both cases transition and copy directly on `self.copy_queue`
            // with `QUEUE_FAMILY_IGNORED` and queue-valid stage/access masks (never
            // submitting `VIDEO_DECODE_KHR` on a non-decode copy queue).
            let pre_barriers = [
                readback_pre_copy_barrier(image, plane0, same_family),
                staging_barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ),
            ];
            let result = match run(
                self.copy_commands,
                self.copy_queue,
                &pre_barriers,
                Some(copy),
            ) {
                Ok(()) => {
                    let post_barriers = [readback_post_copy_barrier(image, plane0, same_family)];
                    run(self.copy_commands, self.copy_queue, &post_barriers, None)
                }
                Err(e) => Err(e),
            };
            if let Err(e) = result {
                cleanup(&self.device, staging, Some(memory));
                return Err(e);
            }
            let layout = self.device.get_image_subresource_layout(
                staging,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            let mapped =
                self.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            let base = mapped.cast::<u8>();
            let row_bytes = display_width * sample_bytes;
            let mut plane = Vec::with_capacity(row_bytes * display_height);
            for y in 0..display_height {
                let start = layout.offset as usize + y * layout.row_pitch as usize;
                // SAFETY: the staging image is HOST_COHERENT (or the fence above made the
                // copy visible) and `start + row_bytes` is inside its allocation.
                let row = std::slice::from_raw_parts(base.add(start), row_bytes);
                plane.extend_from_slice(row);
            }
            self.device.unmap_memory(memory);
            cleanup(&self.device, staging, Some(memory));
            Ok(plane)
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: every handle below was made by this session and is freed exactly once,
        // in reverse creation order (the H.264 session's Drop, adapted).
        if RingTracker::drop_should_wait_timeline(self.signalled) {
            let _ = self.wait_timeline(self.signalled);
        }
        if self.fence_in_flight.load(Ordering::Acquire) {
            let _ = self.wait_fence();
        }
        let _ = self.drain_ring();
        unsafe {
            // Ring slots (see the H.264 session's Drop); parked DecodeOnly
            // leases in `pending_returns` drop with this struct's fields,
            // returning their slots after the pools below cleared.
            let ring_commands: Vec<vk::CommandBuffer> =
                self.ring.iter().map(|slot| slot.commands).collect();
            for slot in self.ring.drain(..) {
                self.device.unmap_memory(slot.bitstream_memory);
                self.device.destroy_buffer(slot.bitstream_buffer, None);
                self.device.free_memory(slot.bitstream_memory, None);
                self.device.destroy_fence(slot.fence, None);
            }
            if !ring_commands.is_empty() {
                self.device.free_command_buffers(self.pool, &ring_commands);
            }
            if !self.bitstream_mapped.is_null() {
                self.device.unmap_memory(self.bitstream_memory);
                self.device.destroy_buffer(self.bitstream_buffer, None);
                self.device.free_memory(self.bitstream_memory, None);
            }
            // Session-owned DPB images and free output slots die here; leased output
            // slots survive with their leases (their images, the timeline semaphore
            // and an owned device are destroyed by their guards at the last drop).
            drop(std::mem::take(&mut self.dpb_images));
            self.output_pool.clear();
            self.device.destroy_fence(self.fence, None);
            if self.copy_pool != self.pool {
                self.device
                    .free_command_buffers(self.copy_pool, &[self.copy_commands]);
                self.device.destroy_command_pool(self.copy_pool, None);
            } else {
                self.device
                    .free_command_buffers(self.pool, &[self.copy_commands]);
            }
            self.device
                .free_command_buffers(self.pool, &[self.commands]);
            self.device.destroy_command_pool(self.pool, None);
            // The timeline semaphore is destroyed by `semaphore_guard` at its last
            // output slot, not here under a possibly-live lease.
            (self.video_queue.destroy_video_session_parameters_khr)(
                self.device.handle(),
                self.session_parameters,
                ptr::null(),
            );
            (self.video_queue.destroy_video_session_khr)(
                self.device.handle(),
                self.video_session,
                ptr::null(),
            );
            for memory in &self.session_memory {
                self.device.free_memory(*memory, None);
            }
            // Device/instance destruction belongs to `device_guard` (last `Arc` drop);
            // a shared session's guard destroys neither.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_bench::HEVC_CLIP;
    use crate::native_decode::HevcParser;

    fn clip_samples() -> Vec<Vec<u8>> {
        crate::mp4::read(HEVC_CLIP).unwrap().samples
    }

    /// The 10-bit Main10 counterpart of the bundled bench clip: 1920x1080@60, 24 frames,
    /// generated with libx265 (`-pix_fmt yuv420p10le -profile:v main10`; ffprobe reports
    /// profile Main 10 / `yuv420p10le`). Kept under desktop-media's own fixtures so it
    /// never ships in the Android APK's bench assets the way `HEVC_CLIP` does.
    const HEVC_MAIN10_CLIP: &[u8] = include_bytes!("../../tests/fixtures/hevc-main10.mp4");

    fn clip10_samples() -> Vec<Vec<u8>> {
        crate::mp4::read(HEVC_MAIN10_CLIP).unwrap().samples
    }

    /// The 8-bit 4:4:4 counterpart clip (256x256, libx265 `high444` / `yuv444p`;
    /// ffprobe reports profile Rext), shared with the D3D12 packed-4:4:4 wave.
    const HEVC_MAIN444_CLIP: &[u8] = include_bytes!("../../tests/fixtures/hevc-main444.mp4");
    /// The 10-bit 4:4:4 counterpart (`yuv444p10le`, profile Rext).
    const HEVC_MAIN444_10BIT_CLIP: &[u8] =
        include_bytes!("../../tests/fixtures/hevc-main444-10bit.mp4");

    fn clip444_samples(ten_bit: bool) -> Vec<Vec<u8>> {
        let clip = if ten_bit {
            HEVC_MAIN444_10BIT_CLIP
        } else {
            HEVC_MAIN444_CLIP
        };
        crate::mp4::read(clip).unwrap().samples
    }

    /// The 4:4:4 fixtures parse as 4:4:4 at their depths and admit at the
    /// session-open checks (capacity params + probed profile): the CPU half of
    /// the ignored Vulkan 4:4:4 gates below, run everywhere so a stale fixture
    /// fails fast.
    #[test]
    fn hevc_444_fixtures_parse_as_444_and_admit() {
        for (ten_bit, minus8) in [(false, 0u8), (true, 2u8)] {
            let samples = clip444_samples(ten_bit);
            let mut parser = HevcParser::new();
            let info = parser
                .parse_access_unit(&samples[0])
                .expect("first AU parses");
            assert_eq!(info.params.chroma_format_idc, 3, "HEVC 4:4:4 fixture");
            assert_eq!(
                (
                    info.params.bit_depth_luma_minus8,
                    info.params.bit_depth_chroma_minus8
                ),
                (minus8, minus8),
                "HEVC 444 fixture depth"
            );
            assert_eq!(
                info.params.profile_tier_level.general_profile_idc, 4,
                "RExt fixture profile"
            );
            assert!(
                open_params(&info.params).is_ok(),
                "HEVC 4:4:4 admits at session open"
            );
            let (profile, _, _) = video_profile_hevc(&info.params).unwrap();
            assert!(
                profile.chroma_subsampling == vk::VideoChromaSubsamplingFlagsKHR::TYPE_444,
                "probed profile is 4:4:4"
            );
            assert!(
                to_std_ptl(&info.params.profile_tier_level).is_ok(),
                "RExt PTL converts to the std profile"
            );
        }
    }

    /// A Vulkan 10-bit plane-0 copy (`copy_plane0_to_host`, samples in the high bits of
    /// each 16-bit word) reduced to true 10-bit codes packed little-endian — the same
    /// code values a low-bits `yuv420p10le` software plane holds. `>> 6` is exact for a
    /// raw `code << 6` word and also inverts the `G10X6` to `R16` UNORM conversion
    /// (`round(code * 65535 / 1023) >> 6 == code` for every 10-bit code), so both sides
    /// of the 10-bit hash compare hash identical codes (see `ffmpeg_luma10_hashes`).
    fn vk10_luma_code_bytes(plane: &[u8]) -> Vec<u8> {
        plane
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|word| (u16::from_le_bytes(*word) >> 6).to_le_bytes())
            .collect()
    }

    /// The gate hashes in display order: native decode returns pictures in
    /// decode order, while the FFmpeg reference emits them in display (POC)
    /// order. Sorting the `(poc, hash)` pairs by POC and taking the first
    /// `count` makes the two sequences comparable on B-frame clips (the x265
    /// Main10 fixture reorders; the 8-bit bench clip happens to be in order, where
    /// the stable sort is a no-op).
    fn display_order_hashes(poc_hashes: &[(i32, String)], count: usize) -> Vec<String> {
        let mut sorted: Vec<(i32, String)> = poc_hashes.to_vec();
        sorted.sort_by_key(|(poc, _)| *poc);
        sorted
            .into_iter()
            .take(count)
            .map(|(_, hash)| hash)
            .collect()
    }

    #[test]
    fn display_order_hashes_sorts_by_poc_and_takes_the_first_count() {
        // The Main10 fixture's real first decode-order POCs: native decode
        // returns hashes for POCs [0, 5, 3, 1, 2, ...] while FFmpeg's first
        // five are POCs [0, 1, 2, 3, 4] — sorting by POC makes them compare,
        // and POC 4 (decoded sixth) displaces POC 5 (decoded second).
        let reordered = vec![
            (0, "p0".to_owned()),
            (5, "p5".to_owned()),
            (3, "p3".to_owned()),
            (1, "p1".to_owned()),
            (2, "p2".to_owned()),
            (4, "p4".to_owned()),
            (10, "p10".to_owned()),
            (8, "p8".to_owned()),
        ];
        assert_eq!(
            display_order_hashes(&reordered, 5),
            ["p0", "p1", "p2", "p3", "p4"],
            "first five in display (POC) order, late-decode pictures excluded"
        );
        // Already-ordered input (the 8-bit bench clip) is unchanged.
        let in_order = vec![
            (0, "A".to_owned()),
            (2, "B".to_owned()),
            (4, "C".to_owned()),
        ];
        assert_eq!(display_order_hashes(&in_order, 5), ["A", "B", "C"]);
    }

    /// The Main10 fixture really reorders: its first pictures' POCs in decode
    /// order are not ascending, so the gate's display-order sort is exercised
    /// (the sorted first pictures are the POCs the FFmpeg reference emits first).
    #[test]
    fn hevc_main10_clip_first_pocs_reorder() {
        let samples = clip10_samples();
        let mut parser = HevcParser::new();
        let mut pocs = Vec::new();
        for au in &samples {
            let info = parser.parse_access_unit(au).expect("clip AU parses");
            pocs.push(info.poc);
            if pocs.len() >= 8 {
                break;
            }
        }
        eprintln!("hevc-main10 first 8 POCs in decode order: {pocs:?}");
        let mut sorted = pocs.clone();
        sorted.sort_unstable();
        eprintln!("hevc-main10 first 8 POCs in display order: {sorted:?}");
        assert_eq!(pocs[0], 0, "IDR opens at POC 0");
        assert_eq!(
            pocs,
            [0, 5, 3, 1, 2, 4, 10, 8],
            "x265 Main10 decode order: POC 5 decodes second, POC 4 sixth"
        );
        assert_eq!(sorted, [0, 1, 2, 3, 4, 5, 8, 10], "display (POC) order");
        assert_ne!(pocs, sorted, "the Main10 clip reorders B-frames");
        // The 8-bit bench clip codes in display order, which is why the
        // 8-bit gate passed with a decode-order compare (the sort is a
        // no-op there).
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let mut pocs8 = Vec::new();
        for au in &samples {
            pocs8.push(parser.parse_access_unit(au).expect("clip AU parses").poc);
            if pocs8.len() >= 8 {
                break;
            }
        }
        eprintln!("hevc 8-bit first 8 POCs in decode order: {pocs8:?}");
        assert!(
            pocs8.windows(2).all(|w| w[0] < w[1]),
            "8-bit bench clip POCs ascend in decode order: {pocs8:?}"
        );
    }

    #[test]
    fn vk10_luma_codes_drop_the_high_bits_padding() {
        let plane: Vec<u8> = [0u16, 1 << 6, 512 << 6, 1023 << 6]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let expected: Vec<u8> = [0u16, 1, 512, 1023]
            .iter()
            .flat_map(|code| code.to_le_bytes())
            .collect();
        assert_eq!(vk10_luma_code_bytes(&plane), expected);
    }

    /// The Main10 fixture is what the 10-bit gates claim it is (Main10, 10-bit luma and
    /// chroma, 1080p60 shape) and the software reference path decodes it to 10-bit
    /// pictures — the frames `vk_decode_hevc_main10_clip_luma10_matches_ffmpeg` hashes
    /// against. A host without the software decoder reports that instead of passing.
    #[test]
    fn hevc_main10_clip_is_main10_and_decodes_in_software() {
        let clip = crate::mp4::read(HEVC_MAIN10_CLIP).expect("Main10 clip parses as mp4");
        assert_eq!(clip.codec, crate::mp4::Codec::Hevc);
        assert_eq!((clip.width, clip.height, clip.fps), (1920, 1080, 60));
        assert_eq!(clip.samples.len(), 24);
        let mut parser = HevcParser::new();
        let first = parser
            .parse_access_unit(&clip.samples[0])
            .expect("first AU parses");
        assert_eq!(
            first.params.profile_tier_level.general_profile_idc, 2,
            "Main10"
        );
        assert_eq!(
            (
                first.params.bit_depth_luma_minus8,
                first.params.bit_depth_chroma_minus8
            ),
            (2, 2),
            "10-bit luma and chroma"
        );
        match ffmpeg_luma10_hashes(
            &clip.samples,
            5,
            u32::from(clip.width),
            u32::from(clip.height),
        ) {
            Some(hashes) => assert_eq!(hashes.len(), 5),
            None => eprintln!(
                "hevc_main10_clip_is_main10_and_decodes_in_software: no 10-bit software \
                 reference available here (the GPU gate reports the same)"
            ),
        }
    }

    fn first_picture() -> (Vec<u8>, HevcPictureInfo) {
        let samples = clip_samples();
        let au = samples[0].clone();
        let mut parser = HevcParser::new();
        let info = parser.parse_access_unit(&au).unwrap();
        (au, info)
    }

    /// Parses AUs 0..=index in order and returns AU `index`'s info (POC/RPS state is
    /// sequential, as a live parser would see them).
    fn picture_at(index: usize) -> (Vec<u8>, HevcPictureInfo) {
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let mut info = None;
        for au in &samples[..=index] {
            info = Some(parser.parse_access_unit(au).unwrap());
        }
        (samples[index].clone(), info.expect("index in range"))
    }

    #[test]
    fn pool_images_enter_their_role_layouts() {
        assert!(
            pool_initial_layout(true) == vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
            "DPB images are reference/setup slots"
        );
        assert!(
            pool_initial_layout(false) == vk::ImageLayout::VIDEO_DECODE_DST_KHR,
            "distinct output images are decode destinations"
        );
    }

    #[test]
    fn open_refuses_formats_lacking_decode_features() {
        let dpb = vk::FormatFeatureFlags::VIDEO_DECODE_DPB_KHR;
        let dst = vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR;
        let storage = vk::FormatFeatureFlags::STORAGE_IMAGE;
        assert!(
            format_features_refused(dpb, dst),
            "DPB format without the OUTPUT feature refuses"
        );
        assert!(
            format_features_refused(dst, dpb),
            "DPB format without the DPB feature refuses"
        );
        assert!(
            format_features_refused(dpb | dst, dpb),
            "output format without the OUTPUT feature refuses"
        );
        assert!(
            format_features_refused(
                vk::FormatFeatureFlags::empty(),
                vk::FormatFeatureFlags::empty()
            ),
            "featureless picked formats refuse"
        );
        assert!(
            !format_features_refused(dpb | dst, dst),
            "complete picked formats open"
        );
        assert!(
            !format_features_refused(dpb | dst | storage, dst | storage),
            "extra features (incl. STORAGE) do not refuse"
        );
    }

    #[test]
    fn setup_reference_info_carries_the_current_picture() {
        let info = build_setup_reference_info(-6, true, false);
        assert_eq!(info.PicOrderCntVal, -6);
        assert_eq!(info.flags.used_for_long_term_reference(), 1);
        assert_eq!(info.flags.unused_for_reference(), 0);
        let short_term = build_setup_reference_info(8, false, false);
        assert_eq!(short_term.PicOrderCntVal, 8);
        assert_eq!(short_term.flags.used_for_long_term_reference(), 0);
        assert_eq!(short_term.flags.unused_for_reference(), 0);
        // A non-reference picture: the always-bound setup slot must read unused.
        let non_reference = build_setup_reference_info(8, false, true);
        assert_eq!(non_reference.flags.used_for_long_term_reference(), 0);
        assert_eq!(non_reference.flags.unused_for_reference(), 1);
    }

    #[test]
    fn std_params_mirror_the_clip_sps_pps_vps() {
        let (_au, info) = first_picture();
        let params = &info.params;
        let owned = OwnedStdHevcParams::build(params).unwrap();
        eprintln!(
            "vk_decode_hevc clip params: profile={} level={} coded={}x{} display={}x{} \
             max_dec_pic_buffering_minus1={:?} scaling_enabled={} sps_scaling_data={} \
             pps_scaling_data={} num_sps_rps={} vps={} lt_present={}",
            params.profile_tier_level.general_profile_idc,
            params.profile_tier_level.general_level_idc,
            params.coded_width,
            params.coded_height,
            params.display_width,
            params.display_height,
            params.max_dec_pic_buffering_minus1,
            params.scaling_list_enabled_flag,
            params.scaling_list_data_present_flag,
            params.pps_scaling_list_data_present_flag,
            params.num_short_term_ref_pic_sets,
            params.vps.is_some(),
            params.long_term_ref_pics_present_flag,
        );
        assert_eq!(
            owned.ptl.general_profile_idc,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
            "Main profile"
        );
        assert_eq!(
            owned.ptl.general_level_idc,
            std_level_idc(params.profile_tier_level.general_level_idc).unwrap()
        );
        assert_eq!(
            owned.sps.chroma_format_idc,
            vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420
        );
        assert_eq!(owned.sps.bit_depth_luma_minus8, 0, "8-bit luma");
        assert_eq!(owned.sps.bit_depth_chroma_minus8, 0, "8-bit chroma");
        assert_eq!(owned.sps.pic_width_in_luma_samples, params.coded_width);
        assert_eq!(owned.sps.pic_height_in_luma_samples, params.coded_height);
        assert_eq!(
            owned.sps.log2_max_pic_order_cnt_lsb_minus4,
            params.log2_max_pic_order_cnt_lsb_minus4
        );
        assert_eq!(
            owned.mgr_sps.max_dec_pic_buffering_minus1,
            params.max_dec_pic_buffering_minus1
        );
        assert_eq!(owned.sps.sps_seq_parameter_set_id, params.sps_id);
        assert_eq!(owned.pps.pps_pic_parameter_set_id, params.pps_id);
        assert_eq!(
            owned.sps.sps_video_parameter_set_id,
            params.video_parameter_set_id
        );
        // Scaling-list pointers follow the signalled data exactly (null = driver defaults).
        assert_eq!(
            owned.sps.pScalingLists.is_null(),
            !params.scaling_list_data_present_flag
        );
        assert_eq!(
            owned.pps.pScalingLists.is_null(),
            !params.pps_scaling_list_data_present_flag,
            "the PPS pointer follows only the PPS flag (the SPS lists apply otherwise)"
        );
        assert_eq!(
            owned.short_term_sets.len() as u32,
            u32::from(params.num_short_term_ref_pic_sets)
        );
        if let Some(vps_params) = params.vps.as_ref() {
            let vps = owned.vps.as_ref().expect("clip VPS mirrored");
            assert_eq!(
                vps.vps_video_parameter_set_id,
                vps_params.video_parameter_set_id
            );
            assert!(!vps.pDecPicBufMgr.is_null(), "VPS DecPicBufMgr fixed up");
            assert!(!vps.pProfileTierLevel.is_null(), "VPS PTL fixed up");
        }
    }

    #[test]
    fn open_params_and_profile_accept_equal_8_and_10_bit_depths_only() {
        let (_au, info) = first_picture();
        let at_depth = |luma_minus8: u8, chroma_minus8: u8| {
            let mut params = info.params.clone();
            params.bit_depth_luma_minus8 = luma_minus8;
            params.bit_depth_chroma_minus8 = chroma_minus8;
            params
        };
        assert!(open_params(&at_depth(0, 0)).is_ok(), "8-bit opens");
        assert!(open_params(&at_depth(2, 2)).is_ok(), "10-bit Main10 opens");
        for (luma, chroma) in [(2, 0), (0, 2), (4, 4), (1, 1)] {
            assert!(
                matches!(
                    open_params(&at_depth(luma, chroma)),
                    Err(VkHevcDecodeError::BadParams(_))
                ),
                "minus8 {luma}/{chroma} refuses"
            );
        }
        // 4:4:4 opens at both depths (the two-plane 4:4:4 formats); 4:2:2 and
        // mono stay refused — there is no 4:2:2 presenter format in scope.
        for minus8 in [0, 2] {
            let mut chroma444 = at_depth(minus8, minus8);
            chroma444.chroma_format_idc = 3;
            assert!(
                open_params(&chroma444).is_ok(),
                "8-/10-bit 4:4:4 opens (minus8 {minus8})"
            );
        }
        for idc in [0, 2] {
            let mut other = at_depth(2, 2);
            other.chroma_format_idc = idc;
            assert!(
                matches!(open_params(&other), Err(VkHevcDecodeError::BadParams(_))),
                "chroma_format_idc {idc} refuses"
            );
        }
        // The probed profile carries the SPS depths, so the format pick follows them.
        let (profile8, _, _) = video_profile_hevc(&at_depth(0, 0)).unwrap();
        assert!(
            profile8.luma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_8
                && profile8.chroma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_8
        );
        let (profile10, _, _) = video_profile_hevc(&at_depth(2, 2)).unwrap();
        assert!(
            profile10.luma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_10
                && profile10.chroma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );
        assert!(
            video_profile_hevc(&at_depth(4, 4)).is_err(),
            "12-bit has no profile depth here"
        );
    }

    #[test]
    fn open_params_refuse_separate_colour_and_unrepresentable_long_term_counts() {
        let (_au, info) = first_picture();
        let mut separate = info.params.clone();
        separate.separate_colour_plane_flag = true;
        assert!(
            matches!(open_params(&separate), Err(VkHevcDecodeError::BadParams(_))),
            "separate colour planes refuse (packed 4:2:0 assumed)"
        );
        // Inter-predicted SPS sets open: the parser reconstructs their
        // per-reference flags and the std conversion mirrors them (a
        // directly-built predicted set without mirror flags refuses in the
        // conversion instead — see
        // `short_term_ref_set_refuses_predicted_without_mirror_flags`).
        let mut inter = info.params.clone();
        inter.short_term_ref_pic_sets.push(HevcShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: true,
            ..Default::default()
        });
        assert!(
            open_params(&inter).is_ok(),
            "inter-predicted SPS RPS opens (flags mirrored by the parser)"
        );
        // SPS long-term streams open within the std 32-entry arrays (the
        // parser refuses only slices signalling more than cros's [16]
        // arrays); a count past 32 is genuinely unrepresentable.
        let mut long_term = info.params.clone();
        long_term.long_term_ref_pics_present_flag = true;
        long_term.num_long_term_ref_pics_sps = 2;
        long_term.lt_ref_pic_poc_lsb_sps = vec![0, 4];
        long_term.used_by_curr_pic_lt_sps_flag = vec![true, false];
        assert!(
            open_params(&long_term).is_ok(),
            "SPS long-term pictures open (std conversion carries them)"
        );
        long_term.num_long_term_ref_pics_sps = 33;
        assert!(
            matches!(
                open_params(&long_term),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "SPS long-term count past the std 32-entry array refuses"
        );
    }

    #[test]
    fn session_extent_rounds_up_to_granularity_and_checks_the_probed_range() {
        let extent = |width: u32, height: u32| vk::Extent2D { width, height };
        let rounded = hevc_session_extent(
            extent(1918, 1079),
            extent(16, 16),
            extent(4096, 2160),
            extent(8, 8),
        )
        .expect("fits the probed range");
        assert_eq!(
            (rounded.width, rounded.height),
            (1920, 1080),
            "rounded UP per dimension"
        );
        assert!(
            hevc_session_extent(
                extent(1918, 1079),
                extent(16, 16),
                extent(1919, 2160),
                extent(8, 8),
            )
            .is_none(),
            "rounded-up width past max refuses the device"
        );
        assert!(
            hevc_session_extent(
                extent(8, 8),
                extent(16, 16),
                extent(4096, 2160),
                extent(8, 8),
            )
            .is_none(),
            "below min refuses the device"
        );
        assert!(
            matches!(
                hevc_session_extent(extent(100, 100), extent(1, 1), extent(4096, 4096), extent(0, 0)),
                Some(found) if found.width == 100 && found.height == 100
            ),
            "zero granularity behaves as no rounding"
        );
        // PTL level vs the probed codec segment cap (Std ordinals: 4.1 = 6).
        assert!(!sps_level_exceeds(
            123,
            vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1
        ));
        assert!(sps_level_exceeds(
            123,
            vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0
        ));
        assert!(
            sps_level_exceeds(31, u32::MAX),
            "unmapped raw level refuses"
        );
        // DPB need vs probed slots/active, under the 60-slot session cap.
        assert_eq!(dpb_need_refusal(6, 16, 6), None);
        assert!(
            dpb_need_refusal(7, 16, 6).is_some(),
            "active limit exceeded"
        );
        assert!(dpb_need_refusal(7, 6, 16).is_some(), "slot limit exceeded");
        assert!(
            dpb_need_refusal(61, 128, 128).is_some(),
            "the 60-slot cap binds"
        );
    }

    #[test]
    fn session_fingerprint_catches_same_id_redefinitions() {
        let (_au, info) = first_picture();
        let base = session_fingerprint(&info.params);
        assert_eq!(base, session_fingerprint(&info.params.clone()));
        let mut resized = info.params.clone();
        resized.coded_width += 16;
        assert_ne!(base, session_fingerprint(&resized), "coded size");
        let mut deeper = info.params.clone();
        deeper.bit_depth_luma_minus8 = 2;
        assert_ne!(base, session_fingerprint(&deeper), "depth");
        let mut chroma = info.params.clone();
        chroma.chroma_format_idc = 0;
        assert_ne!(base, session_fingerprint(&chroma), "chroma");
        let mut separate = info.params.clone();
        separate.separate_colour_plane_flag = true;
        assert_ne!(
            base,
            session_fingerprint(&separate),
            "separate colour plane"
        );
        let mut level = info.params.clone();
        level.profile_tier_level.general_level_idc = 120;
        assert_ne!(base, session_fingerprint(&level), "PTL level");
        let mut vps_level = info.params.clone();
        let current = vps_level
            .vps
            .as_ref()
            .expect("clip carries a VPS")
            .profile_tier_level
            .general_level_idc;
        vps_level
            .vps
            .as_mut()
            .expect("clip carries a VPS")
            .profile_tier_level
            .general_level_idc = if current == 120 { 123 } else { 120 };
        assert_ne!(base, session_fingerprint(&vps_level), "VPS PTL level");
        // PTL fields `to_std_ptl` froze beyond level/tier/profile (the
        // constraint/source flags, both PTLs) must refuse too, naming the
        // set whose PTL changed.
        let mut sps_flag = info.params.clone();
        sps_flag.profile_tier_level.general_progressive_source_flag =
            !sps_flag.profile_tier_level.general_progressive_source_flag;
        let mutated = session_fingerprint(&sps_flag);
        assert_ne!(base, mutated, "SPS PTL progressive flag only");
        assert!(base.refusal(&mutated).starts_with("SPS parameter-set"));

        let mut vps_flag = info.params.clone();
        {
            let vps = vps_flag.vps.as_mut().expect("clip carries a VPS");
            vps.profile_tier_level.general_frame_only_constraint_flag =
                !vps.profile_tier_level.general_frame_only_constraint_flag;
        }
        let mutated = session_fingerprint(&vps_flag);
        assert_ne!(base, mutated, "VPS PTL frame-only flag only");
        assert!(
            base.refusal(&mutated).starts_with("VPS parameter-set"),
            "refusal names the VPS: {}",
            base.refusal(&mutated)
        );
    }

    #[test]
    fn output_disposition_follows_pic_output_flag() {
        let mut info = poc_info(2, false, &[-2], &[]);
        info.pic_output_flag = true;
        assert_eq!(output_disposition(&info), OutputDisposition::Present);
        info.pic_output_flag = false;
        assert_eq!(
            output_disposition(&info),
            OutputDisposition::DecodeOnly,
            "not-for-output pictures decode as references but yield no lease"
        );
    }

    /// The reviewer's three same-id mutations: only an RPS delta value, only
    /// `log2_max_pic_order_cnt_lsb_minus4`, only a PPS flag. `decode_picture`
    /// refuses on any fingerprint mismatch (its first check, before any std
    /// conversion), and the refusal names the SPS/PPS that changed.
    #[test]
    fn fingerprint_refuses_rps_delta_log2_and_pps_only_redefinitions() {
        let (_au, info) = first_picture();
        // Seed one SPS short-term set so a delta-only mutation is possible
        // regardless of the clip's own SPS sets.
        let mut seeded = info.params.clone();
        seeded.short_term_ref_pic_sets.push(HevcShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: false,
            delta_idx_minus1: 0,
            delta_rps_sign: false,
            abs_delta_rps_minus1: 0,
            num_negative_pics: 1,
            num_positive_pics: 0,
            used_by_curr_pic_s0: vec![true],
            used_by_curr_pic_s1: Vec::new(),
            delta_poc_s0: vec![-1],
            delta_poc_s1: Vec::new(),
            num_delta_pocs: 1,
            used_by_curr_pic_flag: Vec::new(),
            use_delta_flag: Vec::new(),
        });
        seeded.num_short_term_ref_pic_sets = seeded.short_term_ref_pic_sets.len() as u8;
        let base = session_fingerprint(&seeded);

        let mut rps_delta = seeded.clone();
        rps_delta.short_term_ref_pic_sets[0].delta_poc_s0[0] = -2;
        let mutated = session_fingerprint(&rps_delta);
        assert_ne!(base, mutated, "RPS delta value only, same SPS id");
        assert!(
            base.refusal(&mutated).starts_with("SPS parameter-set"),
            "refusal names the SPS: {}",
            base.refusal(&mutated)
        );

        let mut log2_lsb = seeded.clone();
        log2_lsb.log2_max_pic_order_cnt_lsb_minus4 ^= 1;
        let mutated = session_fingerprint(&log2_lsb);
        assert_ne!(base, mutated, "log2 POC LSB only, same SPS id");
        assert!(base.refusal(&mutated).starts_with("SPS parameter-set"));

        let mut pps_flag = seeded.clone();
        pps_flag.weighted_pred_flag = !pps_flag.weighted_pred_flag;
        let mutated = session_fingerprint(&pps_flag);
        assert_ne!(base, mutated, "PPS weighted-pred flag only, same PPS id");
        assert!(
            base.refusal(&mutated).starts_with("PPS parameter-set"),
            "refusal names the PPS: {}",
            base.refusal(&mutated)
        );

        let mut pps_payload = seeded.clone();
        pps_payload.num_tile_columns_minus1 = pps_payload.num_tile_columns_minus1.wrapping_add(1);
        let mutated = session_fingerprint(&pps_payload);
        assert_ne!(base, mutated, "PPS tile payload only, same PPS id");
        assert!(base.refusal(&mutated).starts_with("PPS parameter-set"));
    }

    #[test]
    fn std_level_idc_maps_the_raw_ptl_values() {
        assert_eq!(
            std_level_idc(30),
            Some(vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0)
        );
        assert_eq!(
            std_level_idc(123),
            Some(vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1)
        );
        assert_eq!(
            std_level_idc(186),
            Some(vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2)
        );
        assert_eq!(std_level_idc(31), None);
        assert_eq!(std_level_idc(0), None);
        assert_eq!(
            std_profile_idc(1),
            Some(vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN)
        );
        assert_eq!(std_profile_idc(3), None, "unsupported profile refuses");
        assert_eq!(
            std_profile_idc(4),
            Some(
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_FORMAT_RANGE_EXTENSIONS
            ),
            "the 4:4:4 (RExt) profile maps"
        );
        assert_eq!(
            std_profile_idc(2),
            Some(vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10)
        );
        assert_eq!(std_profile_idc(9), None, "SCC extensions refuse visibly");
    }

    #[test]
    fn hevc_444_profile_and_fingerprint_cover_chroma() {
        let (_au, info) = first_picture();
        // The probed profile carries TYPE_444 for a 4:4:4 SPS (4:2:0 keeps
        // TYPE_420) so the caps query answers only with 4:4:4 formats.
        let mut chroma444 = info.params.clone();
        chroma444.chroma_format_idc = 3;
        chroma444.profile_tier_level.general_profile_idc = 4;
        let (profile444, _, _) = video_profile_hevc(&chroma444).unwrap();
        assert!(profile444.chroma_subsampling == vk::VideoChromaSubsamplingFlagsKHR::TYPE_444);
        let (profile420, _, _) = video_profile_hevc(&info.params).unwrap();
        assert!(profile420.chroma_subsampling == vk::VideoChromaSubsamplingFlagsKHR::TYPE_420);
        // A 420 -> 444 switch under the same SPS id must name a parameter
        // change (the fingerprint carries chroma_format_idc), never decode
        // against the open-time 4:2:0 session.
        let base = session_fingerprint(&info.params);
        let mut chroma_only = info.params.clone();
        chroma_only.chroma_format_idc = 3;
        let mutated = session_fingerprint(&chroma_only);
        assert_ne!(base, mutated, "chroma_format_idc only, same SPS id");
        assert!(base.refusal(&mutated).starts_with("SPS parameter-set"));
    }

    #[test]
    fn scaling_lists_convert_dc_and_truncate_32x32() {
        // cros writes the two 32x32 lists at matrixId 0 and 3 only; slot 1 is
        // never written (seeded here as a decoy that must not be read).
        let mut lists32 = [[0u8; 64]; 6];
        lists32[0][0] = 11;
        lists32[1][0] = 99;
        lists32[3][0] = 22;
        let mut lists4 = [[0u8; 16]; 6];
        lists4[0][1] = 44;
        let lists = HevcScalingLists {
            scaling_list_dc_coef_minus8_16x16: [-8, -1, 0, 1, 8, 247],
            scaling_list_dc_coef_minus8_32x32: [0, 99, 0, 8, 0, 0],
            scaling_list_32x32: lists32,
            scaling_list_4x4: lists4,
            ..Default::default()
        };
        let std_lists = to_std_scaling_lists(&lists);
        assert_eq!(std_lists.ScalingListDCCoef16x16, [0, 7, 8, 9, 16, 255]);
        assert_eq!(std_lists.ScalingListDCCoef32x32, [8, 16]);
        assert_eq!(std_lists.ScalingList32x32[0][0], 11);
        assert_eq!(
            std_lists.ScalingList32x32[1][0], 22,
            "second list is slot [3]"
        );
        assert_eq!(std_lists.ScalingList4x4[0][1], 44);
    }

    /// Palette fixtures: SPS entries are cros `u32`, PPS entries cros `u8`;
    /// only the signalled count per component converts, the rest stay zero.
    fn sps_palette_ext(count_minus1: u8) -> HevcSpsSccExtension {
        let mut entries = [[0u32; 128]; 3];
        entries[0][0] = 7;
        entries[0][1] = 8;
        entries[1][0] = 9;
        entries[1][1] = 10;
        entries[2][0] = 11;
        HevcSpsSccExtension {
            curr_pic_ref_enabled_flag: false,
            palette_mode_enabled_flag: true,
            palette_max_size: 4,
            delta_palette_max_predictor_size: 0,
            palette_predictor_initializers_present_flag: true,
            num_palette_predictor_initializer_minus1: count_minus1,
            palette_predictor_initializer: entries,
            motion_vector_resolution_control_idc: 0,
            intra_boundary_filtering_disabled_flag: false,
        }
    }

    fn pps_palette_ext(count: u8) -> HevcPpsSccExtension {
        let mut entries = [[0u8; 128]; 3];
        entries[0][0] = 1;
        entries[0][1] = 2;
        entries[1][0] = 3;
        entries[1][1] = 4;
        entries[2][0] = 5;
        HevcPpsSccExtension {
            curr_pic_ref_enabled_flag: false,
            residual_adaptive_colour_transform_enabled_flag: false,
            slice_act_qp_offsets_present_flag: false,
            act_y_qp_offset_plus5: 0,
            act_cb_qp_offset_plus5: 0,
            act_cr_qp_offset_plus3: 0,
            palette_predictor_initializers_present_flag: true,
            num_palette_predictor_initializers: count,
            monochrome_palette_flag: false,
            luma_bit_depth_entry_minus8: 0,
            chroma_bit_depth_entry_minus8: 0,
            palette_predictor_initializer: entries,
        }
    }

    #[test]
    fn palette_initializers_convert_to_std_entries() {
        let sps = to_std_sps_palette(&sps_palette_ext(1)).unwrap();
        assert_eq!(sps.PredictorPaletteEntries[0][..3], [7, 8, 0]);
        assert_eq!(sps.PredictorPaletteEntries[1][..3], [9, 10, 0]);
        assert_eq!(sps.PredictorPaletteEntries[2][..3], [11, 0, 0]);
        let mut wide = sps_palette_ext(1);
        wide.palette_predictor_initializer[0][1] = 70_000;
        assert!(
            matches!(
                to_std_sps_palette(&wide),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "an SPS entry past the std u16 range refuses instead of truncating"
        );
        let pps = to_std_pps_palette(&pps_palette_ext(2)).unwrap();
        assert_eq!(pps.PredictorPaletteEntries[0][..3], [1, 2, 0]);
        assert_eq!(pps.PredictorPaletteEntries[1][..3], [3, 4, 0]);
        assert_eq!(pps.PredictorPaletteEntries[2][..3], [5, 0, 0]);
    }

    #[test]
    fn palette_pointers_follow_the_present_flags_in_the_built_params() {
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        params.scc_extension = Some(sps_palette_ext(1));
        params.pps_scc_extension = Some(pps_palette_ext(2));
        let owned = OwnedStdHevcParams::build(&params).unwrap();
        assert!(
            !owned.sps.pPredictorPaletteEntries.is_null(),
            "SPS present flag set: entries handed over"
        );
        // SAFETY: fixed up by `build` to point at the boxed `sps_palette`.
        let sps_entries = unsafe { &*owned.sps.pPredictorPaletteEntries };
        assert_eq!(sps_entries.PredictorPaletteEntries[1][1], 10);
        assert!(
            !owned.pps.pPredictorPaletteEntries.is_null(),
            "PPS present flag set: entries handed over"
        );
        // SAFETY: fixed up by `build` to point at the boxed `pps_palette`.
        let pps_entries = unsafe { &*owned.pps.pPredictorPaletteEntries };
        assert_eq!(pps_entries.PredictorPaletteEntries[2][0], 5);

        let mut params = info.params.clone();
        let mut sps_ext = sps_palette_ext(1);
        sps_ext.palette_predictor_initializers_present_flag = false;
        params.scc_extension = Some(sps_ext);
        let mut pps_ext = pps_palette_ext(2);
        pps_ext.palette_predictor_initializers_present_flag = false;
        params.pps_scc_extension = Some(pps_ext);
        let owned = OwnedStdHevcParams::build(&params).unwrap();
        assert!(
            owned.sps.pPredictorPaletteEntries.is_null(),
            "SPS present flag clear: null pointer (driver zero derivation)"
        );
        assert!(
            owned.pps.pPredictorPaletteEntries.is_null(),
            "PPS present flag clear: null pointer (driver SPS derivation)"
        );
    }

    #[test]
    fn short_term_ref_set_converts_cumulative_deltas_and_used_bits() {
        let set = HevcShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: false,
            delta_idx_minus1: 0,
            delta_rps_sign: false,
            abs_delta_rps_minus1: 0,
            num_negative_pics: 2,
            num_positive_pics: 2,
            used_by_curr_pic_s0: vec![true, false],
            used_by_curr_pic_s1: vec![false, true],
            delta_poc_s0: vec![-1, -3],
            delta_poc_s1: vec![2, 5],
            num_delta_pocs: 4,
            used_by_curr_pic_flag: Vec::new(),
            use_delta_flag: Vec::new(),
        };
        let std_set = to_std_short_term_ref_set(&set).unwrap();
        // Cumulative -1,-3 -> steps 1,2 -> minus1 0,1; cumulative 2,5 -> steps 2,3 -> 1,2.
        assert_eq!(std_set.delta_poc_s0_minus1[..2], [0, 1]);
        assert_eq!(std_set.delta_poc_s1_minus1[..2], [1, 2]);
        assert_eq!(std_set.used_by_curr_pic_s0_flag, 0b01);
        assert_eq!(std_set.used_by_curr_pic_s1_flag, 0b10);
        assert_eq!(std_set.used_by_curr_pic_flag, 0b1001);
        assert_eq!(std_set.use_delta_flag, 0, "explicit deltas for every entry");
    }

    #[test]
    fn short_term_ref_set_refuses_non_monotonic_deltas() {
        let set = HevcShortTermRefPicSet {
            num_negative_pics: 2,
            delta_poc_s0: vec![-3, -1],
            used_by_curr_pic_s0: vec![true, true],
            ..Default::default()
        };
        assert!(matches!(
            to_std_short_term_ref_set(&set),
            Err(VkHevcDecodeError::BadParams(_))
        ));
    }

    /// The synthetic inter-predicted set shared with the parser test in
    /// `hevc.rs`: referenced set S0 [-1,-4] / S1 [2] shifted by deltaRps +1
    /// with the zero-crossing entry dropped, the self entry unused — derived
    /// S0 [-3] (used) / S1 [3] (unused), per-reference flags
    /// used [0,1,0,0], use_delta [0,1,1,0] over positions (S0, S0, S1, self).
    fn synthetic_predicted_set() -> HevcShortTermRefPicSet {
        HevcShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: true,
            delta_idx_minus1: 0,
            delta_rps_sign: false,
            abs_delta_rps_minus1: 0,
            num_negative_pics: 1,
            num_positive_pics: 1,
            used_by_curr_pic_s0: vec![true],
            used_by_curr_pic_s1: vec![false],
            delta_poc_s0: vec![-3],
            delta_poc_s1: vec![3],
            num_delta_pocs: 2,
            used_by_curr_pic_flag: vec![false, true, false, false],
            use_delta_flag: vec![false, true, true, false],
        }
    }

    #[test]
    fn predicted_short_term_ref_set_converts_reference_position_masks() {
        let std_set = to_std_short_term_ref_set(&synthetic_predicted_set()).unwrap();
        assert_eq!(
            std_set.flags.inter_ref_pic_set_prediction_flag(),
            1,
            "inter-prediction flag preserved"
        );
        assert_eq!(
            std_set.use_delta_flag, 0b0110,
            "use_delta over ref positions"
        );
        assert_eq!(
            std_set.used_by_curr_pic_flag, 0b0010,
            "used_by_curr_pic_flag over ref positions, not derived entries"
        );
        assert_eq!(
            std_set.used_by_curr_pic_s0_flag, 0b01,
            "derived S0 used mask"
        );
        assert_eq!(std_set.used_by_curr_pic_s1_flag, 0, "derived S1 used mask");
        assert_eq!(
            std_set.delta_poc_s0_minus1[0], 2,
            "step 3 encoded as minus1 2"
        );
        assert_eq!(std_set.delta_poc_s1_minus1[0], 2);
        assert_eq!(std_set.num_negative_pics, 1);
        assert_eq!(std_set.num_positive_pics, 1);
    }

    #[test]
    fn short_term_ref_set_refuses_predicted_without_mirror_flags() {
        let mut no_flags = synthetic_predicted_set();
        no_flags.used_by_curr_pic_flag.clear();
        no_flags.use_delta_flag.clear();
        assert!(
            matches!(
                to_std_short_term_ref_set(&no_flags),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "predicted set with no mirror flags refuses instead of deriving differently"
        );
        let mut stray = synthetic_predicted_set();
        stray.inter_ref_pic_set_prediction_flag = false;
        assert!(
            matches!(
                to_std_short_term_ref_set(&stray),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "explicit set carrying stray per-reference flags refuses"
        );
        let mut wide = synthetic_predicted_set();
        wide.used_by_curr_pic_flag = vec![false; 17];
        wide.use_delta_flag = vec![false; 17];
        wide.use_delta_flag[16] = true;
        assert!(
            matches!(
                to_std_short_term_ref_set(&wide),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "a use_delta bit past the u16 std mask refuses instead of truncating"
        );
    }

    #[test]
    fn predicted_slice_rps_bits_and_ref_delta_count_count_from_mirror_flags() {
        let mut dpb = HevcPocDpb::new(4);
        let poc3 = poc_info(3, false, &[], &[]);
        let refs = dpb.resolve(&poc3).unwrap();
        let slot3 = dpb.apply(&poc3, &refs).unwrap();
        let mut info = poc_info(6, false, &[-3], &[3]);
        info.params.short_term_ref_pic_sets = vec![HevcShortTermRefPicSet {
            num_negative_pics: 2,
            num_positive_pics: 1,
            used_by_curr_pic_s0: vec![true, true],
            used_by_curr_pic_s1: vec![false],
            delta_poc_s0: vec![-1, -4],
            delta_poc_s1: vec![2],
            num_delta_pocs: 3,
            ..Default::default()
        }];
        info.params.num_short_term_ref_pic_sets = 1;
        info.curr_rps_idx = 1;
        info.short_term_ref_pic_set = synthetic_predicted_set();
        let std_pic = build_std_picture_info(&info, &dpb).unwrap();
        // inter(1) + ue(delta_idx 0)(1) + sign(1) + ue(abs_delta 0)(1), then
        // per ref position: unused entries cost 2 bits, the used one costs 1:
        // 4 + 2 + 1 + 2 + 2 = 11.
        assert_eq!(std_pic.NumBitsForSTRefPicSetInSlice, 11);
        assert_eq!(
            std_pic.NumDeltaPocsOfRefRpsIdx, 3,
            "referenced SPS set carries 3 delta POCs"
        );
        assert_eq!(
            std_pic.RefPicSetStCurrBefore,
            [slot3 as u8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            "the used negative (POC 3) keeps its slot; the unused positive lists nothing"
        );
        assert_eq!(std_pic.RefPicSetStCurrAfter, [0xFF; 8]);
    }

    /// The expected `RefPicSetStCurr*` array for used POCs: their DPB slots in
    /// order, padded with `STD_VIDEO_H265_NO_REFERENCE_PICTURE` (0xFF).
    fn expected_ref_set(dpb: &HevcPocDpb, used_pocs: &[i32]) -> [u8; 8] {
        let mut out = [0xFFu8; 8];
        for (index, &poc) in used_pocs.iter().enumerate() {
            out[index] = dpb.slot_of(poc).expect("used POC is in the DPB") as u8;
        }
        out
    }

    /// A synthetic picture info cloned from the clip's AU1 shape (real parameter sets,
    /// mutated picture identity) for the POC-table tests.
    fn poc_info(poc: i32, is_idr: bool, neg: &[i32], pos: &[i32]) -> HevcPictureInfo {
        let (_au, mut info) = picture_at(1);
        info.poc = poc;
        info.pic_order_cnt_lsb = poc as u32;
        info.is_idr = is_idr;
        info.is_irap = is_idr;
        info.is_reference = true;
        info.short_term_ref_pic_set_sps_flag = false;
        info.short_term_ref_pic_set
            .inter_ref_pic_set_prediction_flag = false;
        info.short_term_ref_pic_set.num_negative_pics = neg.len() as u8;
        info.short_term_ref_pic_set.num_positive_pics = pos.len() as u8;
        info.short_term_ref_pic_set.delta_poc_s0 = neg.to_vec();
        info.short_term_ref_pic_set.delta_poc_s1 = pos.to_vec();
        info.short_term_ref_pic_set.used_by_curr_pic_s0 = vec![true; neg.len()];
        info.short_term_ref_pic_set.used_by_curr_pic_s1 = vec![true; pos.len()];
        info.short_term_ref_pic_set.num_delta_pocs = (neg.len() + pos.len()) as u32;
        info.short_term_ref_poc_deltas = neg.iter().chain(pos.iter()).copied().collect();
        info.num_long_term_sps = 0;
        info.num_long_term_pics = 0;
        info.lt_idx_sps.clear();
        info.poc_lsb_lt.clear();
        info.used_by_curr_pic_lt.clear();
        info.delta_poc_msb_present_flag.clear();
        info.delta_poc_msb_cycle_lt.clear();
        info
    }

    #[test]
    fn poc_table_resolves_rps_by_poc_and_clears_on_idr() {
        let mut dpb = HevcPocDpb::new(4);
        let idr = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&idr).unwrap();
        let slot0 = dpb.apply(&idr, &refs).unwrap();
        assert_eq!(dpb.slot_of(0), Some(slot0));

        let pic2 = poc_info(2, false, &[-2], &[]);
        let refs = dpb.resolve(&pic2).unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].poc, 0);
        assert_eq!(refs[0].slot, slot0);
        dpb.apply(&pic2, &refs).unwrap();

        // POC 4 references POC 2 (-2) and POC 0 (-4), plus a future POC 6 (+2) that is
        // unused-by-current here only if present: delta +2 with used=true must refuse
        // (no slot at 6), while the negatives resolve.
        let pic4_missing = poc_info(4, false, &[-2, -4], &[2]);
        assert_eq!(
            dpb.resolve(&pic4_missing),
            Err(VkHevcDecodeError::MissingReference(6))
        );
        assert_eq!(dpb.len(), 2, "failed resolve mutates nothing");

        let mut dpb = HevcPocDpb::new(4);
        let refs = dpb.resolve(&idr).unwrap();
        dpb.apply(&idr, &refs).unwrap();
        let pic2 = poc_info(2, false, &[-2], &[]);
        let refs = dpb.resolve(&pic2).unwrap();
        dpb.apply(&pic2, &refs).unwrap();
        let pic4 = poc_info(4, false, &[-2, -4], &[]);
        let refs = dpb.resolve(&pic4).unwrap();
        assert_eq!(
            refs.iter().map(|r| r.poc).collect::<Vec<_>>(),
            vec![2, 0],
            "signalled negative order preserved"
        );
        dpb.apply(&pic4, &refs).unwrap();
        assert!(dpb.slot_of(4).is_some());

        let idr2 = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&idr2).unwrap();
        dpb.apply(&idr2, &refs).unwrap();
        assert_eq!(dpb.len(), 1, "IDR clears every prior picture");
        assert_eq!(dpb.slot_of(4), None);
        assert_eq!(dpb.slot_of(2), None);
    }

    #[test]
    fn poc_table_long_term_pins_then_exhausts() {
        fn lt_info(poc: i32, lt_pocs: &[i32]) -> HevcPictureInfo {
            let mut info = poc_info(poc, false, &[], &[]);
            info.num_long_term_pics = lt_pocs.len() as u8;
            info.poc_lsb_lt = lt_pocs.iter().map(|&p| p as u32).collect();
            info.used_by_curr_pic_lt = vec![true; lt_pocs.len()];
            info.delta_poc_msb_present_flag = vec![false; lt_pocs.len()];
            info.delta_poc_msb_cycle_lt = vec![0; lt_pocs.len()];
            info
        }
        let mut dpb = HevcPocDpb::new(2);
        let idr = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&idr).unwrap();
        dpb.apply(&idr, &refs).unwrap();
        let pic1 = poc_info(1, false, &[-1], &[]);
        let refs = dpb.resolve(&pic1).unwrap();
        dpb.apply(&pic1, &refs).unwrap();

        // POC 2 references POC 0 long-term: the pin lands, POC 1 (lowest short-term) evicts.
        let pic2 = lt_info(2, &[0]);
        let refs = dpb.resolve(&pic2).unwrap();
        assert_eq!(refs.len(), 1);
        assert!(refs[0].long_term);
        assert_eq!(refs[0].poc, 0);
        dpb.apply(&pic2, &refs).unwrap();
        assert!(
            dpb.is_long_term_pinned(0),
            "long-term pin survives pool pressure"
        );
        assert_eq!(dpb.slot_of(1), None, "lowest short-term evicted");

        // POC 3 long-term-references POC 0 too; POC 2 evicts.
        let pic3 = lt_info(3, &[0]);
        let refs = dpb.resolve(&pic3).unwrap();
        dpb.apply(&pic3, &refs).unwrap();
        assert_eq!(dpb.slot_of(2), None);

        // POC 4 long-term-references both occupants: both pin, nothing can be evicted.
        let pic4 = lt_info(4, &[0, 3]);
        let refs = dpb.resolve(&pic4).unwrap();
        assert_eq!(
            dpb.apply(&pic4, &refs),
            Err(VkHevcDecodeError::DpbExhausted)
        );
        assert_eq!(dpb.len(), 2, "exhaustion leaves the table untouched-sized");
    }

    /// SPS-indexed long-term entries resolve through the SPS arrays
    /// (`lt_idx_sps` -> `lt_ref_pic_poc_lsb_sps` / `used_by_curr_pic_lt_sps_flag`),
    /// exactly as HEVC §7.4.8 derives them: the picture's own signalled
    /// `poc_lsb_lt`/`used_by_curr_pic_lt` placeholders are deliberately stale
    /// here, so only the SPS derivation can produce POCs 4 and 0. The std SPS
    /// build carries the same arrays, and unrepresentable counts refuse.
    #[test]
    fn sps_long_term_entries_resolve_and_build_the_std_set() {
        let mut dpb = HevcPocDpb::new(4);
        let idr = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&idr).unwrap();
        let slot0 = dpb.apply(&idr, &refs).unwrap();
        let pic4 = poc_info(4, false, &[-4], &[]);
        let refs = dpb.resolve(&pic4).unwrap();
        let slot4 = dpb.apply(&pic4, &refs).unwrap();

        let mut info = poc_info(6, false, &[], &[]);
        info.params.long_term_ref_pics_present_flag = true;
        info.params.num_long_term_ref_pics_sps = 2;
        info.params.lt_ref_pic_poc_lsb_sps = vec![0, 4];
        info.params.used_by_curr_pic_lt_sps_flag = vec![true, true];
        info.num_long_term_sps = 2;
        info.num_long_term_pics = 0;
        info.lt_idx_sps = vec![1, 0];
        info.poc_lsb_lt = vec![0, 0];
        info.used_by_curr_pic_lt = vec![false, false];
        info.delta_poc_msb_present_flag = vec![false, false];
        info.delta_poc_msb_cycle_lt = vec![0, 0];

        let refs = dpb.resolve(&info).unwrap();
        assert_eq!(
            refs.iter()
                .map(|reference| reference.poc)
                .collect::<Vec<_>>(),
            vec![4, 0],
            "SPS-indexed entries derive POCs through lt_idx_sps order"
        );
        assert!(refs.iter().all(|reference| reference.long_term));
        let std_pic = build_std_picture_info(&info, &dpb).unwrap();
        assert_eq!(
            std_pic.RefPicSetLtCurr,
            [slot4 as u8, slot0 as u8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            "LtCurr carries the SPS-derived long-term slots"
        );
        dpb.apply(&info, &refs).unwrap();
        assert!(dpb.is_long_term_pinned(4), "SPS long-term entry pins POC 4");
        assert!(dpb.is_long_term_pinned(0), "SPS long-term entry pins POC 0");

        let owned = OwnedStdHevcParams::build(&info.params).unwrap();
        assert_eq!(owned.sps.num_long_term_ref_pics_sps, 2);
        assert!(!owned.sps.pLongTermRefPicsSps.is_null());
        // SAFETY: fixed up by `build` to point at the boxed `long_term`.
        let lt = unsafe { &*owned.sps.pLongTermRefPicsSps };
        assert_eq!(lt.used_by_curr_pic_lt_sps_flag, 0b11);
        assert_eq!(lt.lt_ref_pic_poc_lsb_sps[..2], [0, 4]);

        let mut too_many = info.params.clone();
        too_many.num_long_term_ref_pics_sps = 33;
        assert!(matches!(
            to_std_long_term_sps(&too_many),
            Err(VkHevcDecodeError::BadParams(_))
        ));
        let mut short = info.params.clone();
        short.lt_ref_pic_poc_lsb_sps = vec![0];
        assert!(
            matches!(
                to_std_long_term_sps(&short),
                Err(VkHevcDecodeError::BadParams(_))
            ),
            "mirror arrays shorter than the signalled count refuse"
        );
    }

    #[test]
    fn poc_table_allocation_never_evicts_a_listed_reference() {
        // Capacity-clamped pool (3 slots) full of POC 0, 2, 4. A picture listing all three
        // must exhaust instead of evicting the listed POC 0 into its own slot; a
        // picture listing only POC 4 evicts the unlisted POC 0 and keeps POC 4.
        let mut dpb = HevcPocDpb::new(3);
        for info in [
            poc_info(0, true, &[], &[]),
            poc_info(2, false, &[-2], &[]),
            poc_info(4, false, &[-2, -4], &[]),
        ] {
            let refs = dpb.resolve(&info).unwrap();
            dpb.apply(&info, &refs).unwrap();
        }
        let all_listed = poc_info(6, false, &[-2, -4, -6], &[]);
        let refs = dpb.resolve(&all_listed).unwrap();
        assert_eq!(refs.len(), 3);
        assert_eq!(
            dpb.apply(&all_listed, &refs),
            Err(VkHevcDecodeError::DpbExhausted),
            "every occupant is a listed reference: allocation must refuse"
        );
        assert!(
            dpb.slot_of(0).is_some(),
            "the listed lowest-POC reference was not evicted"
        );

        let one_listed = poc_info(6, false, &[-2], &[]);
        let refs = dpb.resolve(&one_listed).unwrap();
        dpb.apply(&one_listed, &refs).unwrap();
        assert_eq!(dpb.slot_of(0), None, "the unlisted lowest POC made room");
        assert!(dpb.slot_of(4).is_some(), "the listed reference survives");
        assert!(dpb.slot_of(6).is_some(), "the current picture was inserted");
    }

    #[test]
    fn poc_table_does_not_guess_a_cycle_for_a_long_term_picture() {
        let mut dpb = HevcPocDpb::new(3);
        let anchor = dpb.apply(&poc_info(0, true, &[], &[]), &[]).unwrap();
        let mut info = poc_info(200, false, &[], &[]);
        info.params.log2_max_pic_order_cnt_lsb_minus4 = 4;
        info.params.long_term_ref_pics_present_flag = true;
        info.num_long_term_pics = 1;
        info.poc_lsb_lt = vec![0];
        info.used_by_curr_pic_lt = vec![true];
        info.delta_poc_msb_present_flag = vec![false];
        // POC 0 is the only matching retained picture even after half a cycle.
        assert_eq!(dpb.resolve(&info).unwrap()[0].slot, anchor);
        let picture = build_std_picture_info(&info, &dpb).unwrap();
        assert_eq!(picture.RefPicSetLtCurr[0], anchor as u8);

        // An explicit out-of-range cycle must not wrap or silently alias POC 0.
        info.delta_poc_msb_present_flag[0] = true;
        info.delta_poc_msb_cycle_lt = vec![1 << 24];
        assert!(matches!(
            dpb.resolve(&info),
            Err(VkHevcDecodeError::BadParams(_))
        ));
        assert!(matches!(
            build_std_picture_info(&info, &dpb),
            Err(VkHevcDecodeError::BadParams(_))
        ));
        info.used_by_curr_pic_lt[0] = false;
        assert!(matches!(
            dpb.apply(&info, &[]),
            Err(VkHevcDecodeError::BadParams(_))
        ));
        assert_eq!(dpb.slot_of(0), Some(anchor));
        assert_eq!(dpb.len(), 1);
        let bad_short_term = poc_info(i32::MIN, false, &[-1], &[]);
        assert!(matches!(
            dpb.resolve(&bad_short_term),
            Err(VkHevcDecodeError::BadParams(_))
        ));
    }

    #[test]
    fn poc_table_releases_replaced_long_term_slots() {
        let mut dpb = HevcPocDpb::new(2);
        dpb.apply(&poc_info(0, true, &[], &[]), &[]).unwrap();
        let mut info = poc_info(1, false, &[], &[]);
        info.num_long_term_pics = 1;
        info.params.long_term_ref_pics_present_flag = true;
        info.delta_poc_msb_present_flag = vec![true];
        info.delta_poc_msb_cycle_lt = vec![0];
        info.used_by_curr_pic_lt = vec![true];
        for poc in 1..16 {
            info.poc = poc;
            info.pic_order_cnt_lsb = poc as u32;
            info.poc_lsb_lt = vec![(poc - 1) as u32];
            let refs = dpb.resolve(&info).unwrap();
            let target = dpb.apply(&info, &refs).unwrap();
            assert_ne!(target, refs[0].slot);
            assert!(dpb.is_long_term_pinned(poc - 1));
            assert!(dpb.slot_of(poc - 2).is_none());
        }
    }

    #[test]
    fn poc_table_keeps_a_recovery_picture_across_multiple_poc_cycles() {
        let mut dpb = HevcPocDpb::new(3);
        let anchor = dpb.apply(&poc_info(0, true, &[], &[]), &[]).unwrap();
        let mut info = poc_info(1, false, &[-1], &[]);
        dpb.apply(&info, &dpb.resolve(&info).unwrap()).unwrap();
        info.params.log2_max_pic_order_cnt_lsb_minus4 = 4;
        info.params.long_term_ref_pics_present_flag = true;
        info.num_long_term_pics = 1;
        info.poc_lsb_lt = vec![0];
        info.delta_poc_msb_present_flag = vec![true];
        info.delta_poc_msb_cycle_lt = vec![0];
        info.used_by_curr_pic_lt = vec![false];
        for poc in 2..=769 {
            info.poc = poc;
            info.pic_order_cnt_lsb = poc as u32 & 255;
            info.delta_poc_msb_cycle_lt[0] = poc as u32 >> 8;
            // The recovery anchor stays in the RPS, unused until needed.
            info.used_by_curr_pic_lt[0] = poc == 769;
            let refs = dpb.resolve(&info).unwrap();
            assert_eq!(refs[0].poc, poc - 1);
            if poc == 769 {
                assert_eq!(refs[1].slot, anchor);
                assert_ne!(refs[0].slot, anchor);
                let picture = build_std_picture_info(&info, &dpb).unwrap();
                assert_eq!(picture.RefPicSetLtCurr[0], anchor as u8);
            } else {
                assert_eq!(refs.len(), 1);
            }
            assert_ne!(dpb.apply(&info, &refs).unwrap(), anchor);
            assert_eq!(dpb.slot_of(0), Some(anchor));
        }
    }

    #[test]
    fn poc_table_dead_unused_refs_need_no_slot() {
        let mut dpb = HevcPocDpb::new(2);
        let idr = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&idr).unwrap();
        dpb.apply(&idr, &refs).unwrap();
        // delta -4 (POC -4, never inserted) but unused-by-current: resolves fine.
        let mut info = poc_info(2, false, &[-2, -4], &[]);
        info.short_term_ref_pic_set.used_by_curr_pic_s0 = vec![true, false];
        let refs = dpb.resolve(&info).unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].poc, 0);
    }

    #[test]
    fn clip_sequence_resolves_through_the_poc_table() {
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let mut dpb = HevcPocDpb::new(8);
        for (index, au) in samples.iter().enumerate() {
            let info = parser.parse_access_unit(au).unwrap();
            let refs = dpb
                .resolve(&info)
                .unwrap_or_else(|e| panic!("AU {index} poc {} must resolve: {e}", info.poc));
            dpb.apply(&info, &refs).unwrap();
            assert!(dpb.slot_of(info.poc).is_some(), "AU {index} inserted");
            assert!(dpb.len() <= 8);
        }
    }

    /// Regression for the laptop HEVC gate (780M, slots=3): hashes 1–2 matched
    /// FFmpeg and 3–5 diverged. The std RefPicSet arrays were built as 64-bit
    /// used-bit masks instead of DPB slot indices, so AU2 (the third picture,
    /// first with two used references) carried `RefPicSetStCurrBefore = [3, 0,
    /// …]` — slot 3 does not exist in a 3-slot session — and AU1 carried
    /// `[1, …]`, its own setup slot. Drives the gate shape (30 AUs, 3 slots)
    /// through resolve + std-info build + apply and pins the first pictures'
    /// arrays exactly, then asserts the slot invariants for every picture.
    #[test]
    fn clip_std_ref_sets_point_at_the_referenced_slots() {
        const NO_REF: u8 = 0xFF;
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let mut dpb = HevcPocDpb::new(3);
        for (index, au) in samples.iter().take(30).enumerate() {
            let info = parser.parse_access_unit(au).unwrap();
            let refs = dpb
                .resolve(&info)
                .unwrap_or_else(|e| panic!("AU {index} poc {} must resolve: {e}", info.poc));
            let std_pic = build_std_picture_info(&info, &dpb)
                .unwrap_or_else(|e| panic!("AU {index} poc {} must build: {e}", info.poc));
            let set = &info.short_term_ref_pic_set;
            let used_pocs = |deltas: &[i32], used: &[bool]| -> Vec<i32> {
                deltas
                    .iter()
                    .zip(used.iter())
                    .filter_map(|(&delta, &used)| used.then_some(info.poc + delta))
                    .collect()
            };
            assert_eq!(
                std_pic.RefPicSetStCurrBefore,
                expected_ref_set(
                    &dpb,
                    &used_pocs(&set.delta_poc_s0, &set.used_by_curr_pic_s0),
                ),
                "AU {index} poc {}: StCurrBefore must carry the used negative \
                 references' DPB slots",
                info.poc,
            );
            assert_eq!(
                std_pic.RefPicSetStCurrAfter,
                expected_ref_set(
                    &dpb,
                    &used_pocs(&set.delta_poc_s1, &set.used_by_curr_pic_s1),
                ),
                "AU {index} poc {}: StCurrAfter must carry the used positive \
                 references' DPB slots",
                info.poc,
            );
            let lt_used: Vec<i32> = info
                .used_by_curr_pic_lt
                .iter()
                .enumerate()
                .filter(|&(_, &used)| used)
                .map(|(i, _)| long_term_poc(&info, i, &dpb).unwrap())
                .collect();
            assert_eq!(
                std_pic.RefPicSetLtCurr,
                expected_ref_set(&dpb, &lt_used),
                "AU {index} poc {}: LtCurr must carry the used long-term \
                 references' DPB slots",
                info.poc,
            );
            assert_eq!(
                std_pic.NumDeltaPocsOfRefRpsIdx, 0,
                "AU {index} poc {}: slice-signalled non-predicted sets carry no \
                 referenced-RPS delta count",
                info.poc,
            );
            // The gate's hashed pictures, pinned exactly (slots cycle
            // 0,1,2,0,1… as the 3-slot pool evicts the lowest POC).
            match index {
                0 => assert_eq!(std_pic.RefPicSetStCurrBefore, [NO_REF; 8], "AU0 IDR"),
                1 => assert_eq!(
                    std_pic.RefPicSetStCurrBefore,
                    [0, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF],
                    "AU1 poc 1 references POC 0 at slot 0 (the mask bug sent [1, 0, …])"
                ),
                2 => assert_eq!(
                    std_pic.RefPicSetStCurrBefore,
                    [1, 0, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF],
                    "AU2 poc 2 references POC 1 (slot 1) then POC 0 (slot 0); \
                     the mask bug sent [3, 0, …], a nonexistent slot"
                ),
                3 => assert_eq!(
                    std_pic.RefPicSetStCurrBefore,
                    [2, 1, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF],
                    "AU3 poc 3 references POC 2 (slot 2) then POC 1 (slot 1)"
                ),
                4 => assert_eq!(
                    std_pic.RefPicSetStCurrBefore,
                    [0, 2, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF, NO_REF],
                    "AU4 poc 4 references POC 3 (slot 0) then POC 2 (slot 2)"
                ),
                _ => {}
            }
            let current = dpb.apply(&info, &refs).unwrap();
            assert_eq!(
                dpb.slot_of(info.poc),
                Some(current),
                "AU {index} poc {}: setup slot is the applied slot",
                info.poc,
            );
            assert!(
                !refs.iter().any(|reference| reference.slot == current),
                "AU {index} poc {}: the current picture must never reuse a \
                 referenced slot",
                info.poc,
            );
        }
    }

    /// The arrays are compacted slot lists (HEVC §8.3.2 step 2 collects only
    /// used-by-current POCs), not positions in the full delta list: an unused
    /// entry takes no slot position in Before, After does not shift by the
    /// negative count, and an unused long-term entry takes no LtCurr position.
    #[test]
    fn std_ref_sets_compact_used_entries_in_signalled_order() {
        let mut dpb = HevcPocDpb::new(4);
        for info in [
            poc_info(0, true, &[], &[]),
            poc_info(2, false, &[-2], &[]),
            poc_info(4, false, &[-2, -4], &[]),
            poc_info(5, false, &[-1, -3, -5], &[]),
        ] {
            let refs = dpb.resolve(&info).unwrap();
            dpb.apply(&info, &refs).unwrap();
        }
        // Slots now hold POC 0, 2, 4, 5 at 0, 1, 2, 3.
        let mut b_pic = poc_info(3, false, &[-1, -3], &[1, 2]);
        b_pic.short_term_ref_pic_set.used_by_curr_pic_s0 = vec![true, false];
        b_pic.short_term_ref_pic_set.used_by_curr_pic_s1 = vec![false, true];
        let std_pic = build_std_picture_info(&b_pic, &dpb).unwrap();
        assert_eq!(
            std_pic.RefPicSetStCurrBefore,
            [1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            "only the used negative (POC 2, slot 1) is listed, 0xFF-padded"
        );
        assert_eq!(
            std_pic.RefPicSetStCurrAfter,
            [3, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            "the used positive (POC 5, slot 3) is compacted to position 0, \
             past the unused POC 4 entry"
        );

        let mut lt_pic = poc_info(6, false, &[], &[]);
        lt_pic.num_long_term_pics = 2;
        lt_pic.poc_lsb_lt = vec![0, 4];
        lt_pic.used_by_curr_pic_lt = vec![false, true];
        lt_pic.delta_poc_msb_present_flag = vec![false, false];
        lt_pic.delta_poc_msb_cycle_lt = vec![0, 0];
        let std_pic = build_std_picture_info(&lt_pic, &dpb).unwrap();
        assert_eq!(
            std_pic.RefPicSetLtCurr,
            [2, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            "only the used long-term entry (POC 4, slot 2) is listed, compacted"
        );
    }

    #[test]
    fn slice_packing_rebuilds_annex_b_at_phase1_ranges() {
        let (au, info) = first_picture();
        let mut packed = Vec::new();
        let offsets = pack_hevc_slice_ranges(&au, &info, &mut packed).unwrap();
        assert_eq!(offsets.len(), info.slices.len());
        assert!(!offsets.is_empty());
        assert_eq!(offsets[0], 0);
        for (slice, offset) in info.slices.iter().zip(&offsets) {
            let at = *offset as usize;
            assert_eq!(&packed[at..at + 4], &[0, 0, 0, 1], "start code per slice");
            // HEVC NAL header byte: nal_unit_type in bits 1..7 (IDR_N_LP = 20 here).
            assert_eq!(
                (packed[at + 4] >> 1) & 0x3F,
                info.nal_unit_type,
                "packed bytes carry the slice NAL header"
            );
            assert_eq!(
                &packed[at + 4..at + 4 + (slice.nal_range.end - slice.nal_range.start)],
                &au[slice.nal_range.clone()],
                "packed bytes are the Phase-1 NAL range verbatim"
            );
        }
        let expected: usize = info
            .slices
            .iter()
            .map(|slice| 4 + (slice.nal_range.end - slice.nal_range.start))
            .sum();
        assert_eq!(packed.len(), expected);
    }

    #[test]
    fn std_picture_info_carries_slot_indices_and_bit_count() {
        let (_au0, idr) = picture_at(0);
        let (_au, info) = picture_at(1);
        let set = &info.short_term_ref_pic_set;
        eprintln!(
            "vk_decode_hevc AU1: poc={} nal={} slice_poc_lsb={} sps_flag={} inter={} \
             neg={:?} pos={:?} used_s0={:?} used_s1={:?} lt={:?} slice_type={:?}",
            info.poc,
            info.nal_unit_type,
            info.pic_order_cnt_lsb,
            info.short_term_ref_pic_set_sps_flag,
            set.inter_ref_pic_set_prediction_flag,
            set.delta_poc_s0,
            set.delta_poc_s1,
            set.used_by_curr_pic_s0,
            set.used_by_curr_pic_s1,
            info.used_by_curr_pic_lt,
            info.slice_type,
        );
        // AU1 references the AU0 IDR, so seed the DPB with it first (the
        // pre-apply state `decode_picture` builds the std info against).
        let mut dpb = HevcPocDpb::new(3);
        let idr_refs = dpb.resolve(&idr).unwrap();
        dpb.apply(&idr, &idr_refs).unwrap();
        let std_pic = build_std_picture_info(&info, &dpb).unwrap();
        assert_eq!(std_pic.PicOrderCntVal, info.poc);
        // Not the current set's delta count: FFmpeg sends the referenced
        // SPS set's count only for a slice-signalled inter-predicted set,
        // and 0 for SPS and slice non-predicted sets alike.
        assert_eq!(
            std_pic.NumDeltaPocsOfRefRpsIdx, 0,
            "no referenced-RPS delta count for a non-predicted set"
        );
        if info.short_term_ref_pic_set_sps_flag {
            assert_eq!(
                std_pic.NumBitsForSTRefPicSetInSlice, 0,
                "SPS sets count no slice bits"
            );
        } else if set.inter_ref_pic_set_prediction_flag {
            // The parser-mirrored flags count the bits (see
            // `predicted_slice_rps_bits_and_ref_delta_count_count_from_mirror_flags`);
            // reaching here with a predicted AU1 means the clip changed shape.
            panic!("AU1 slice RPS predicted: pin its bit count here");
        } else {
            // AU1's set (one negative delta -1, used): ue(1) + ue(0) + ue(0) + 1 = 3+1+1+1.
            assert_eq!(std_pic.NumBitsForSTRefPicSetInSlice, 6);
        }
        // Slot arrays: the DPB slot of each used POC in signalled order,
        // padded with 0xFF (NO_REFERENCE) — never bitmasks over the RPS.
        let used_pocs = |deltas: &[i32], used: &[bool]| -> Vec<i32> {
            deltas
                .iter()
                .zip(used.iter())
                .filter_map(|(&delta, &used)| used.then_some(info.poc + delta))
                .collect()
        };
        assert_eq!(
            std_pic.RefPicSetStCurrBefore,
            expected_ref_set(
                &dpb,
                &used_pocs(&set.delta_poc_s0, &set.used_by_curr_pic_s0)
            ),
            "StCurrBefore carries used negative POCs' slots"
        );
        assert_eq!(
            std_pic.RefPicSetStCurrAfter,
            expected_ref_set(
                &dpb,
                &used_pocs(&set.delta_poc_s1, &set.used_by_curr_pic_s1)
            ),
            "StCurrAfter carries used positive POCs' slots"
        );
        let lt_used: Vec<i32> = info
            .used_by_curr_pic_lt
            .iter()
            .enumerate()
            .filter(|&(_, &used)| used)
            .map(|(index, _)| long_term_poc(&info, index, &dpb).unwrap())
            .collect();
        assert_eq!(
            std_pic.RefPicSetLtCurr,
            expected_ref_set(&dpb, &lt_used),
            "LtCurr carries used long-term POCs' slots"
        );
        eprintln!(
            "vk_decode_hevc AU1 std pic: NumBits={} num_delta_pocs={} before={:?} after={:?} lt={:?}",
            std_pic.NumBitsForSTRefPicSetInSlice,
            std_pic.NumDeltaPocsOfRefRpsIdx,
            std_pic.RefPicSetStCurrBefore,
            std_pic.RefPicSetStCurrAfter,
            std_pic.RefPicSetLtCurr,
        );
    }

    #[test]
    fn inter_predicted_slice_rps_without_mirror_flags_refuses_at_picture_info_stage() {
        // Flipping the inter flag on the clip's explicit AU1 set leaves no
        // reconstructed per-reference flags: the bit count cannot be derived
        // and the build refuses rather than guessing (parser-built predicted
        // sets carry the flags and count — see the synthetic test above).
        let (_au, mut info) = picture_at(1);
        info.short_term_ref_pic_set_sps_flag = false;
        info.short_term_ref_pic_set
            .inter_ref_pic_set_prediction_flag = true;
        assert!(matches!(
            build_std_picture_info(&info, &HevcPocDpb::new(3)),
            Err(VkHevcDecodeError::BadParams(_))
        ));
    }

    #[test]
    fn pps_scaling_pointer_follows_only_the_pps_flag() {
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        params.pps_scaling_list_data_present_flag = false;
        params.scaling_list_data_present_flag = true;
        let owned = OwnedStdHevcParams::build(&params).unwrap();
        assert!(
            owned.pps.pScalingLists.is_null(),
            "PPS flag clear: null pointer, the SPS lists apply"
        );
        assert!(
            !owned.sps.pScalingLists.is_null(),
            "SPS flag set: the SPS lists are handed over"
        );
        params.pps_scaling_list_data_present_flag = true;
        let owned = OwnedStdHevcParams::build(&params).unwrap();
        assert!(
            !owned.pps.pScalingLists.is_null(),
            "PPS flag set: the PPS lists are handed over"
        );
    }

    #[test]
    fn short_term_rps_count_must_match_the_resolved_sets() {
        assert!(hevc_short_term_sets_valid(0, 0));
        assert!(hevc_short_term_sets_valid(2, 2));
        assert!(hevc_short_term_sets_valid(32, 32));
        assert!(
            !hevc_short_term_sets_valid(2, 1),
            "a named set the array does not carry refuses"
        );
        assert!(
            !hevc_short_term_sets_valid(0, 1),
            "sets beyond the signalled count refuse"
        );
        assert!(
            !hevc_short_term_sets_valid(33, 33),
            "over the spec's 32-set range refuses"
        );
        // The refusal reaches `OwnedStdHevcParams::build` as `BadParams`
        // before any std struct is handed to the driver.
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        params.num_short_term_ref_pic_sets = (params.short_term_ref_pic_sets.len() + 1) as u8;
        assert!(matches!(
            OwnedStdHevcParams::build(&params),
            Err(VkHevcDecodeError::BadParams(_))
        ));
    }

    #[test]
    fn vps_ptl_mirrors_independently_of_the_sps_ptl() {
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        let sps_level = params.profile_tier_level.general_level_idc;
        let vps_level = if sps_level == 120 { 123 } else { 120 };
        let vps_tier = !params.profile_tier_level.general_tier_flag;
        {
            let vps = params.vps.as_mut().expect("clip carries a VPS");
            vps.profile_tier_level.general_level_idc = vps_level;
            vps.profile_tier_level.general_tier_flag = vps_tier;
        }
        let owned = OwnedStdHevcParams::build(&params).unwrap();
        assert_eq!(
            owned.ptl.general_level_idc,
            std_level_idc(sps_level).unwrap(),
            "the SPS std PTL still carries the SPS values"
        );
        let std_vps = owned.vps.as_ref().expect("clip VPS mirrored");
        assert!(!std_vps.pProfileTierLevel.is_null(), "VPS PTL fixed up");
        assert!(
            !ptr::eq(std_vps.pProfileTierLevel, ptr::from_ref(&owned.ptl)),
            "the VPS PTL is its own storage, not the SPS PTL aliased"
        );
        // SAFETY: fixed up by `build` to point at the boxed `vps_ptl` field.
        let vps_ptl = unsafe { &*std_vps.pProfileTierLevel };
        assert_eq!(
            vps_ptl.general_level_idc,
            std_level_idc(vps_level).unwrap(),
            "the Std VPS carries the signalled VPS level"
        );
        assert_eq!(vps_ptl.flags.general_tier_flag(), u32::from(vps_tier));
        assert_eq!(
            owned.vps_ptl.expect("owned VPS PTL").general_level_idc,
            std_level_idc(vps_level).unwrap()
        );
    }

    #[test]
    fn idr_picture_counts_no_st_ref_pic_set_bits() {
        let (_au, mut info) = picture_at(1);
        info.is_idr = true;
        info.is_irap = true;
        info.short_term_ref_pic_set_sps_flag = false;
        info.short_term_ref_pic_set
            .inter_ref_pic_set_prediction_flag = false;
        let std_pic = build_std_picture_info(&info, &HevcPocDpb::new(3)).unwrap();
        assert_eq!(
            std_pic.NumBitsForSTRefPicSetInSlice, 0,
            "IDR signals no st_ref_pic_set syntax"
        );
        assert_eq!(
            std_pic.RefPicSetStCurrBefore, [0xFFu8; 8],
            "IDR derives empty reference lists"
        );
        assert_eq!(std_pic.RefPicSetStCurrAfter, [0xFFu8; 8]);
        assert_eq!(std_pic.RefPicSetLtCurr, [0xFFu8; 8]);
    }

    #[test]
    fn owned_std_hevc_params_populates_true_chroma_format_idc_for_444() {
        let samples = clip444_samples(false);
        let mut parser = HevcParser::new();
        let info = parser.parse_access_unit(&samples[0]).expect("4:4:4 AU0");
        assert_eq!(info.params.chroma_format_idc, 3);
        let owned = OwnedStdHevcParams::build(&info.params).unwrap();
        assert_eq!(
            owned.sps.chroma_format_idc,
            vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_444
        );
    }

    #[test]
    fn explicit_slice_rps_includes_inter_prediction_bit_when_sps_has_rps() {
        let mut dpb = HevcPocDpb::new(4);
        let poc0 = poc_info(0, true, &[], &[]);
        let refs = dpb.resolve(&poc0).unwrap();
        dpb.apply(&poc0, &refs).unwrap();

        let mut info = poc_info(1, false, &[-1], &[]);
        info.params.num_short_term_ref_pic_sets = 0;
        let without_sps = build_std_picture_info(&info, &dpb).unwrap();
        // No SPS RPS: no inter_ref_pic_set_prediction_flag bit -> ue(1)+ue(0)+ue(0)+1 = 6 bits.
        assert_eq!(without_sps.NumBitsForSTRefPicSetInSlice, 6);

        info.params.num_short_term_ref_pic_sets = 1;
        let with_sps = build_std_picture_info(&info, &dpb).unwrap();
        // SPS has >= 1 RPS: st_ref_pic_set(stRpsIdx != 0) starts with 1-bit inter flag -> 7 bits.
        assert_eq!(with_sps.NumBitsForSTRefPicSetInSlice, 7);
    }

    #[test]
    fn dedup_references_merges_long_term_on_duplicate_slots() {
        let refs = vec![
            PocRef {
                slot: 2,
                poc: 0,
                long_term: false,
            },
            PocRef {
                slot: 1,
                poc: 4,
                long_term: false,
            },
            PocRef {
                slot: 2,
                poc: 0,
                long_term: true,
            },
            PocRef {
                slot: 1,
                poc: 4,
                long_term: false,
            },
        ];
        assert_eq!(
            dedup_references(&refs),
            vec![
                PocRef {
                    slot: 2,
                    poc: 0,
                    long_term: true
                },
                PocRef {
                    slot: 1,
                    poc: 4,
                    long_term: false
                },
            ],
            "first-seen order, long-term merged onto the duplicate slot"
        );
    }

    /// The Phase 2 gate: decode the clip's first 30 access units natively and compare
    /// the luma hash of the first complete pictures against the software FFmpeg path
    /// (`media::VideoDecoder` with no hardware, `Codec::Hevc`). A device without video
    /// decode reports its caps and returns — that is a probe result, not a pass.
    /// NEVER RUN HERE: this host is banned from Vulkan decode execution.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h265; \
                run with --ignored --nocapture on a suitable host (never the banned one)"]
    fn vk_decode_hevc_clip_luma_matches_ffmpeg() {
        use sha2::{Digest, Sha256};
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        eprintln!(
            "vk_decode_hevc gate: profile={} level={} coded={}x{} display={}x{} \
             max_dec_pic_buffering={:?}",
            params.profile_tier_level.general_profile_idc,
            params.profile_tier_level.general_level_idc,
            params.coded_width,
            params.coded_height,
            params.display_width,
            params.display_height,
            params.max_dec_pic_buffering_minus1,
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode_hevc gate: UNSUPPORTED here: {error}");
                return;
            }
        };
        eprintln!(
            "vk_decode_hevc gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        // Hash every decoded picture with its POC, then compare in display
        // (POC) order: native decode returns decode order, FFmpeg display
        // order, and a reordering clip's first decoded pictures are not its
        // first displayed ones (see `display_order_hashes`).
        let mut vk_poc_hashes: Vec<(i32, String)> = Vec::new();
        let mut parser = HevcParser::new();
        for (index, au) in samples.iter().take(30).enumerate() {
            let info = parser
                .parse_access_unit(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            let decoded = session
                .decode_picture(au, &info)
                .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"))
                .expect("clip pictures are for output");
            let plane = session
                .copy_plane0_to_host(decoded.output_image)
                .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
            assert_eq!(
                plane.len(),
                (params.display_width * params.display_height) as usize
                    * plane0_bytes_per_sample(session.output_format),
                "tight display luma rows (2 bytes/sample at 10-bit)"
            );
            vk_poc_hashes.push((info.poc, format!("{:x}", Sha256::digest(&plane))));
        }
        eprintln!(
            "vk_decode_hevc gate: POCs in decode order (first 8): {:?}",
            vk_poc_hashes
                .iter()
                .take(8)
                .map(|(poc, _)| *poc)
                .collect::<Vec<_>>()
        );
        let vk_hashes = display_order_hashes(&vk_poc_hashes, HASHED);
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed (decode order): {vk_poc_hashes:?}"
        );
        match ffmpeg_luma_hashes(
            &samples,
            HASHED,
            params.display_width,
            params.display_height,
        ) {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode_hevc gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode_hevc gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(vk_hashes, ffmpeg_hashes, "luma must match FFmpeg exactly");
            }
            None => {
                eprintln!(
                    "vk_decode_hevc gate: no FFmpeg luma reference available here; \
                     native hashes (stability across runs not compared): {vk_hashes:?}"
                );
            }
        }
    }

    /// The 10-bit Main10 gate: the 8-bit gate above with the Main10 fixture. The session
    /// must open the 10-bit two-plane output (asserted, never an 8-bit fall-through), and
    /// both sides hash true 10-bit luma codes — the Vulkan copy's high-bits words reduced
    /// by `vk10_luma_code_bytes`, the software plane by `ffmpeg_luma10_hashes` — so the
    /// compare is exact, not a downconvert or a non-zero check. A device without video
    /// decode reports its caps and returns. NEVER RUN HERE: this host is banned from
    /// Vulkan decode execution.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h265 \
                (10-bit 4:2:0); run with --ignored --nocapture on a suitable host \
                (never the banned one)"]
    fn vk_decode_hevc_main10_clip_luma10_matches_ffmpeg() {
        use sha2::{Digest, Sha256};
        let samples = clip10_samples();
        let mut parser = HevcParser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        assert_eq!(
            params.profile_tier_level.general_profile_idc, 2,
            "Main10 fixture"
        );
        assert_eq!(
            (params.bit_depth_luma_minus8, params.bit_depth_chroma_minus8),
            (2, 2),
            "10-bit fixture"
        );
        eprintln!(
            "vk_decode_hevc Main10 gate: profile={} level={} coded={}x{} display={}x{} \
             max_dec_pic_buffering={:?}",
            params.profile_tier_level.general_profile_idc,
            params.profile_tier_level.general_level_idc,
            params.coded_width,
            params.coded_height,
            params.display_width,
            params.display_height,
            params.max_dec_pic_buffering_minus1,
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode_hevc Main10 gate: UNSUPPORTED here: {error}");
                return;
            }
        };
        assert_eq!(
            session.output_format.as_raw(),
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16.as_raw(),
            "a Main10 session opens the 10-bit two-plane output, never 8-bit"
        );
        eprintln!(
            "vk_decode_hevc Main10 gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        // Hash every decoded picture with its POC, then compare in display
        // (POC) order: this x265 clip reorders B-frames, so native decode
        // order and the FFmpeg display order differ within the first five
        // pictures (see `display_order_hashes`).
        let mut vk_poc_hashes: Vec<(i32, String)> = Vec::new();
        let mut parser = HevcParser::new();
        for (index, au) in samples.iter().take(30).enumerate() {
            let info = parser
                .parse_access_unit(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            let decoded = session
                .decode_picture(au, &info)
                .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"))
                .expect("clip pictures are for output");
            let plane = session
                .copy_plane0_to_host(decoded.output_image)
                .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
            assert_eq!(
                plane.len(),
                (params.display_width * params.display_height) as usize * 2,
                "tight display luma rows, 2 bytes/sample at 10-bit"
            );
            vk_poc_hashes.push((
                info.poc,
                format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&plane))),
            ));
        }
        eprintln!(
            "vk_decode_hevc Main10 gate: POCs in decode order (first 8): {:?}",
            vk_poc_hashes
                .iter()
                .take(8)
                .map(|(poc, _)| *poc)
                .collect::<Vec<_>>()
        );
        let vk_hashes = display_order_hashes(&vk_poc_hashes, HASHED);
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed (decode order): {vk_poc_hashes:?}"
        );
        match ffmpeg_luma10_hashes(
            &samples,
            HASHED,
            params.display_width,
            params.display_height,
        ) {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode_hevc Main10 gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode_hevc Main10 gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(
                    vk_hashes, ffmpeg_hashes,
                    "10-bit luma must match FFmpeg exactly"
                );
            }
            None => {
                eprintln!(
                    "vk_decode_hevc Main10 gate: no FFmpeg 10-bit luma reference available \
                     here; native hashes (stability across runs not compared): {vk_hashes:?}"
                );
            }
        }
    }

    /// Shared body of the 4:4:4 gates below: decode the fixture natively, assert
    /// the session opened the two-plane 4:4:4 output of the fixture's depth
    /// (never a 4:2:0 format), hash plane 0 of the first pictures in display
    /// (POC) order, and compare against the software FFmpeg path's luma
    /// (`ffmpeg_luma_hashes` at 8-bit, code-reduced `ffmpeg_luma10_hashes` at
    /// 10-bit). A device without video decode reports its caps and returns.
    /// NEVER RUN HERE: this host is banned from Vulkan decode execution.
    fn run_hevc_444_gate(ten_bit: bool) {
        use sha2::{Digest, Sha256};
        let samples = clip444_samples(ten_bit);
        let mut parser = HevcParser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        assert_eq!(params.chroma_format_idc, 3, "4:4:4 fixture");
        assert_eq!(
            params.bit_depth_luma_minus8 == 2,
            ten_bit,
            "fixture depth matches the gate"
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!(
                    "vk_decode_hevc {} 4:4:4 gate: UNSUPPORTED here: {error}",
                    if ten_bit { "10-bit" } else { "8-bit" }
                );
                return;
            }
        };
        let expected = if ten_bit {
            vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16
        } else {
            vk::Format::G8_B8R8_2PLANE_444_UNORM
        };
        assert_eq!(
            session.output_format.as_raw(),
            expected.as_raw(),
            "a 4:4:4 session opens the two-plane 4:4:4 output of its depth, never 4:2:0"
        );
        eprintln!(
            "vk_decode_hevc 4:4:4 gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        let mut vk_poc_hashes: Vec<(i32, String)> = Vec::new();
        let mut parser = HevcParser::new();
        for (index, au) in samples.iter().take(30).enumerate() {
            let info = parser
                .parse_access_unit(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            let decoded = session
                .decode_picture(au, &info)
                .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"))
                .expect("clip pictures are for output");
            let plane = session
                .copy_plane0_to_host(decoded.output_image)
                .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
            let sample_bytes = plane0_bytes_per_sample(session.output_format);
            assert_eq!(
                plane.len(),
                (params.display_width * params.display_height) as usize * sample_bytes,
                "tight display luma rows ({sample_bytes} bytes/sample)"
            );
            let digest = if ten_bit {
                Sha256::digest(vk10_luma_code_bytes(&plane))
            } else {
                Sha256::digest(&plane)
            };
            vk_poc_hashes.push((info.poc, format!("{digest:x}")));
        }
        let vk_hashes = display_order_hashes(&vk_poc_hashes, HASHED);
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed (decode order): {vk_poc_hashes:?}"
        );
        let ffmpeg_hashes = if ten_bit {
            ffmpeg_luma10_hashes(
                &samples,
                HASHED,
                params.display_width,
                params.display_height,
            )
        } else {
            ffmpeg_luma_hashes(
                &samples,
                HASHED,
                params.display_width,
                params.display_height,
            )
        };
        match ffmpeg_hashes {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode_hevc 4:4:4 gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode_hevc 4:4:4 gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(vk_hashes, ffmpeg_hashes, "luma must match FFmpeg exactly");
            }
            None => {
                eprintln!(
                    "vk_decode_hevc 4:4:4 gate: no FFmpeg luma reference available here; \
                     native hashes (stability across runs not compared): {vk_hashes:?}"
                );
            }
        }
    }

    /// The 8-bit 4:4:4 gate (see `run_hevc_444_gate`): the session must lease
    /// `G8_B8R8_2PLANE_444_UNORM` and plane-0 hashes must match FFmpeg's
    /// software `yuv444p` luma exactly. Presenter sampling of the 4:4:4 image
    /// is not gate-verified here (decode-to-output readback only).
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h265 \
                (8-bit 4:4:4); run with --ignored --nocapture on a suitable host \
                (never the banned one)"]
    fn vk_decode_hevc_main444_clip_luma_matches_ffmpeg() {
        run_hevc_444_gate(false);
    }

    /// The 10-bit 4:4:4 gate (see `run_hevc_444_gate`): the session must lease
    /// `G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16` and true 10-bit luma codes
    /// must match FFmpeg's software `yuv444p10le` plane exactly.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h265 \
                (10-bit 4:4:4); run with --ignored --nocapture on a suitable host \
                (never the banned one)"]
    fn vk_decode_hevc_main444_10bit_clip_luma10_matches_ffmpeg() {
        run_hevc_444_gate(true);
    }

    /// Median/p95/mean of bench durations (p95 nearest-rank: `ceil(0.95 * n)`th
    /// smallest). Empty input reads as zero so a degenerate clip cannot panic
    /// the timing print.
    fn bench_stats(
        durations: &[std::time::Duration],
    ) -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
    ) {
        use std::time::Duration;
        if durations.is_empty() {
            return (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        }
        let mut sorted = durations.to_vec();
        sorted.sort();
        let median = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2]
        } else {
            (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2
        };
        let p95 = sorted[(sorted.len() * 95).div_ceil(100).saturating_sub(1)];
        let mean = durations.iter().copied().sum::<Duration>()
            / u32::try_from(durations.len()).unwrap_or(u32::MAX);
        (median, p95, mean)
    }

    /// Decode-latency bench (timing only, no pixel/hash assertion): opens the
    /// session exactly like the gate above, runs one untimed full-clip warmup
    /// pass, then times five full-clip passes. Per timed AU it reports both
    /// halves of the asynchronous submit (see the H.264 bench): `submit_us`
    /// is the interval before `Session::decode_picture` to its return (no
    /// in-call wait any more), and `ready_us` extends the same start to an
    /// explicit bench-only `wait_timeline` — on the lease's value, or on the
    /// session's last signalled value for a not-for-output `Ok(None)` AU
    /// (its intervals still count). `throughput_au_s` is the timed AUs over
    /// the wall clock of the five timed passes. It excludes the Phase-1
    /// parse (before the interval opens), the gate's plane-0 host copy (not
    /// done here) and the lease drop. A fresh parser per pass replays the
    /// gate's parse sequence identically; the first AU's IDR clears the
    /// session POC table. NEVER RUN HERE: this host is banned from Vulkan
    /// decode execution (see the module header).
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h265; \
                run with --ignored --nocapture on a suitable host (never the banned one)"]
    fn gpu_bench_hevc_vk_decode_latency() {
        use std::time::Instant;
        let samples = clip_samples();
        let mut parser = HevcParser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("BENCH gpu_bench_hevc_vk_decode_latency unsupported: {error}");
                return;
            }
        };
        // Warmup: one full untimed pass (fresh parser, like each timed pass).
        {
            let mut parser = HevcParser::new();
            for (index, au) in samples.iter().enumerate() {
                let info = parser
                    .parse_access_unit(au)
                    .unwrap_or_else(|e| panic!("AU {index}: {e}"));
                let decoded = session
                    .decode_picture(au, &info)
                    .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"));
                drop(decoded);
            }
        }
        let mut submit_all = Vec::new();
        let mut submit_no_first = Vec::new();
        let mut ready_all = Vec::new();
        let timed_start = Instant::now();
        for _pass in 0..5 {
            let mut parser = HevcParser::new();
            for (index, au) in samples.iter().enumerate() {
                let info = parser
                    .parse_access_unit(au)
                    .unwrap_or_else(|e| panic!("AU {index}: {e}"));
                let start = Instant::now();
                let decoded = session
                    .decode_picture(au, &info)
                    .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"));
                // submit_us: `decode_picture` return (async acknowledgement).
                let submit_elapsed = start.elapsed();
                // ready_us: explicit bench-only wait for GPU completion.
                let ready_value = decoded
                    .as_ref()
                    .map_or(session.signalled, |picture| picture.semaphore_value);
                session
                    .wait_timeline(ready_value)
                    .unwrap_or_else(|e| panic!("bench ready wait AU {index}: {e}"));
                let ready_elapsed = start.elapsed();
                drop(decoded);
                submit_all.push(submit_elapsed);
                ready_all.push(ready_elapsed);
                if index > 0 {
                    submit_no_first.push(submit_elapsed);
                }
            }
        }
        let timed_wall = timed_start.elapsed();
        let (median, p95, mean) = bench_stats(&submit_all);
        let (median_no_first, ..) = bench_stats(&submit_no_first);
        let (ready_median, ready_p95, ready_mean) = bench_stats(&ready_all);
        let throughput = submit_all.len() as f64 / timed_wall.as_secs_f64();
        eprintln!(
            "BENCH gpu_bench_hevc_vk_decode_latency codec=hevc api=vk au_per_pass={} \
             passes=5 au_timed={} median_ms={:.3} p95_ms={:.3} mean_ms={:.3} \
             median_no_first_ms={:.3} ready_median_ms={:.3} ready_p95_ms={:.3} \
             ready_mean_ms={:.3} throughput_au_s={throughput:.1}",
            samples.len(),
            submit_all.len(),
            median.as_secs_f64() * 1_000.0,
            p95.as_secs_f64() * 1_000.0,
            mean.as_secs_f64() * 1_000.0,
            median_no_first.as_secs_f64() * 1_000.0,
            ready_median.as_secs_f64() * 1_000.0,
            ready_p95.as_secs_f64() * 1_000.0,
            ready_mean.as_secs_f64() * 1_000.0,
        );
    }

    /// Luma hashes (SHA-256 over tight display rows) of the first `count` software-decoded
    /// HEVC pictures, or `None` when the software decoder cannot run here. The bundled
    /// clip is 8-bit, so the hash compare this feeds is exercised 8-bit only; a 10-bit
    /// software frame's rows are read tight at 2 bytes/sample here, but equality with
    /// the Vulkan `R16` copy is not claimed (see the H.264 gate's helper).
    fn ffmpeg_luma_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::Hevc,
            crate::media::Hardware::None,
            2,
            false,
        )
        .ok()?;
        let mut hashes = Vec::new();
        for (index, sample) in samples.iter().enumerate() {
            if hashes.len() >= count {
                break;
            }
            let pts = index as i64;
            let mut status = decoder.send(sample, pts);
            if status == crate::media::AGAIN {
                while matches!(decoder.receive(), crate::media::Received::Frame(_)) {}
                status = decoder.send(sample, pts);
            }
            if status < 0 {
                return None;
            }
            loop {
                match decoder.receive() {
                    crate::media::Received::Frame(frame) => {
                        if hashes.len() < count {
                            let info = frame.info();
                            if info.data[0].is_null() || info.linesize[0] <= 0 {
                                return None;
                            }
                            let rows = (info.height.max(0) as usize).min(display_height as usize);
                            let sample_bytes = if info.ten_bit != 0 { 2 } else { 1 };
                            let width = (display_width as usize * sample_bytes)
                                .min(info.linesize[0] as usize);
                            let mut digest = Sha256::new();
                            // SAFETY: the software frame's plane 0 is host memory of
                            // linesize[0] x height, live while `frame` is.
                            unsafe {
                                for y in 0..rows {
                                    let start = info.data[0].add(y * info.linesize[0] as usize);
                                    digest.update(std::slice::from_raw_parts(start, width));
                                }
                            }
                            hashes.push(format!("{:x}", digest.finalize()));
                        }
                    }
                    crate::media::Received::None => break,
                    crate::media::Received::Error => return None,
                }
            }
        }
        (hashes.len() == count).then_some(hashes)
    }

    /// 10-bit counterpart of `ffmpeg_luma_hashes`: SHA-256 over tight display luma rows
    /// of the first `count` software-decoded pictures, reduced to true 10-bit codes
    /// packed little-endian — the representation `vk10_luma_code_bytes` produces from
    /// the Vulkan copy, so the Main10 gate compares codes, not stored layouts. The
    /// software plane's layout is read from its frame kind: `FRAME_YUV420P10` and
    /// `FRAME_YUV444P10` samples sit in the low bits, `FRAME_P010` samples in the
    /// high bits; any other kind, or a non-10-bit frame, yields `None` (no usable
    /// reference) rather than a hash over the wrong plane.
    fn ffmpeg_luma10_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::Hevc,
            crate::media::Hardware::None,
            2,
            false,
        )
        .ok()?;
        let mut hashes = Vec::new();
        for (index, sample) in samples.iter().enumerate() {
            if hashes.len() >= count {
                break;
            }
            let pts = index as i64;
            let mut status = decoder.send(sample, pts);
            if status == crate::media::AGAIN {
                while matches!(decoder.receive(), crate::media::Received::Frame(_)) {}
                status = decoder.send(sample, pts);
            }
            if status < 0 {
                return None;
            }
            loop {
                match decoder.receive() {
                    crate::media::Received::Frame(frame) => {
                        if hashes.len() < count {
                            let info = frame.info();
                            if info.data[0].is_null() || info.linesize[0] <= 0 || info.ten_bit == 0
                            {
                                return None;
                            }
                            let high_bits = match info.kind {
                                crate::media::FRAME_YUV420P10 | crate::media::FRAME_YUV444P10 => {
                                    false
                                }
                                crate::media::FRAME_P010 => true,
                                _ => return None,
                            };
                            let rows = (info.height.max(0) as usize).min(display_height as usize);
                            let width = (display_width as usize * 2).min(info.linesize[0] as usize);
                            let mut digest = Sha256::new();
                            // SAFETY: the software frame's plane 0 is host memory of
                            // linesize[0] x height, live while `frame` is.
                            unsafe {
                                for y in 0..rows {
                                    let start = info.data[0].add(y * info.linesize[0] as usize);
                                    let row = std::slice::from_raw_parts(start, width);
                                    for word in row.as_chunks::<2>().0 {
                                        let stored = u16::from_le_bytes(*word);
                                        let code = if high_bits {
                                            stored >> 6
                                        } else {
                                            stored & 0x3FF
                                        };
                                        digest.update(code.to_le_bytes());
                                    }
                                }
                            }
                            hashes.push(format!("{:x}", digest.finalize()));
                        }
                    }
                    crate::media::Received::None => break,
                    crate::media::Received::Error => return None,
                }
            }
        }
        (hashes.len() == count).then_some(hashes)
    }

    #[test]
    fn session_fingerprint_verify_matches_and_catches_redefinitions_without_cloning() {
        let (_au, info) = first_picture();
        let base = session_fingerprint(&info.params);
        base.verify(&info.params)
            .expect("matching params pass verify");

        let mut vps_ptl = info.params.clone();
        let vps = vps_ptl.vps.as_mut().expect("clip carries a VPS");
        vps.profile_tier_level.general_frame_only_constraint_flag =
            !vps.profile_tier_level.general_frame_only_constraint_flag;
        let err = base.verify(&vps_ptl).unwrap_err();
        assert!(err.starts_with("VPS parameter-set"), "{err}");

        let mut pps_qp = info.params.clone();
        pps_qp.init_qp_minus26 = pps_qp.init_qp_minus26.wrapping_add(1);
        let err = base.verify(&pps_qp).unwrap_err();
        assert!(err.starts_with("PPS parameter-set"), "{err}");

        let mut pps_tiles = info.params.clone();
        pps_tiles.column_width_minus1.push(3);
        let err = base.verify(&pps_tiles).unwrap_err();
        assert!(err.starts_with("PPS parameter-set"), "{err}");

        let mut sps_size = info.params.clone();
        sps_size.coded_width += 16;
        let err = base.verify(&sps_size).unwrap_err();
        assert!(err.starts_with("SPS parameter-set"), "{err}");

        let mut sps_lt = info.params.clone();
        sps_lt.lt_ref_pic_poc_lsb_sps.push(1);
        let err = base.verify(&sps_lt).unwrap_err();
        assert!(err.starts_with("SPS parameter-set"), "{err}");
    }

    #[test]
    fn mapped_slice_packs_hevc_annex_b_with_tail_padding() {
        let (au, info) = first_picture();
        let mut expected = Vec::new();
        let expected_offsets = pack_hevc_slice_ranges(&au, &info, &mut expected).unwrap();
        let packed_len = annex_b_slices_len(&au, info.slices.iter().map(|s| &s.nal_range))
            .expect("annex_b_slices_len succeeds");
        assert_eq!(packed_len, expected.len());
        let padded = padded_bitstream_size(packed_len, 128, packed_len + 256)
            .unwrap()
            .unwrap();
        let mut staging = vec![0xBBu8; padded + 8];
        // SAFETY: `staging` owns writable bytes covering `padded + 8`.
        let mut mapped = unsafe { MappedSlice::new(staging.as_mut_ptr(), padded) };
        let offsets = pack_hevc_slice_ranges(&au, &info, &mut mapped).unwrap();
        mapped.zero_pad(padded);
        assert_eq!(offsets, expected_offsets);
        assert_eq!(&staging[..expected.len()], &expected[..]);
        assert!(staging[expected.len()..padded].iter().all(|&b| b == 0));
        assert!(staging[padded..].iter().all(|&b| b == 0xBB));
    }
}
