//! Phase 2 AV1 of the native FFmpeg-free desktop decoders: a standalone native AV1
//! Vulkan Video decode session (`VK_KHR_video_decode_queue` + `VK_KHR_video_decode_av1`)
//! fed by Phase 1's `av1::Av1Parser` (`Av1PictureInfo`). It mirrors `vk_decode`'s
//! H.264 / `vk_decode_hevc`'s HEVC session shape â€” probe, DPB/output pools,
//! distinct-output leasing, timeline submits â€” and hands out the same
//! `vk_decode::OutputLease`/`DecodedPicture` types, so the presenter's in-place
//! sampling (`Planes::sample_vk_image`, Linux) works unchanged.
//!
//! Supported subset (everything else refuses visibly, never silently): 8-bit
//! 4:2:0 (the presenter samples the one two-plane `G8_B8R8_2PLANE_420_UNORM`
//! image), 10-bit 4:2:0 (the two-plane
//! `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16` image, sampled as `R16`/`R16G16`
//! planes), and 8-/10-bit 4:4:4 at sequence profile 1 (the two-plane
//! `G8_B8R8_2PLANE_444_UNORM` / `G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16`
//! images, sampled as full-resolution planes; the probed profile carries
//! `TYPE_444` so the caps query only answers with 4:4:4 formats, and a driver
//! offering only 3-plane 4:4:4 refuses visibly at the format pick). 12-bit,
//! mono, 4:2:2 and profile 2 refuse here and at the rung predicate, not
//! copied. One sequence per session (a sequence change is
//! `BadParams`),
//! distinct output images only. `show_existing_frame` pictures carry no tile
//! data and the std picture info has no show flag, so they are not submitted:
//! the session resolves `frame_to_show_map_idx` through the slot mirror and
//! re-leases the retained DST output of the picture that refreshed that
//! slot (see `Session::decode_show_existing`/`Session::retained_dst`) —
//! FFmpeg's own shape (`av1dec.c` re-emits the referenced frame's DST
//! `AVFrame` directly and never copies out of its DPB pool). A transfer
//! copy out of a DPB-usage image returns bytes matching FFmpeg on no rows
//! on the laptop AMD driver (hardware reference reads and DST readbacks
//! are correct), and no packed interpretation matched the lease, so there
//! is deliberately no DPB copy-out (image→image or staging-unpack) left.
//! The referenced frame is presented again without touching DPB/mirror
//! state, and its DST slot cannot be reused while a slot still names it.
//!
//! # Ash 0.38 `StdVideoDecodeAV1*` audit (field-by-field against the mirrors)
//!
//! `StdVideoAV1SequenceHeader` is fully covered by `Av1SeqParams` as-is â€”
//! flags, profile, size bits, `max_frame_*_minus_1` (mirror stores +1),
//! frame-id lengths, order-hint bits, forced-tools fields, `pColorConfig`
//! (all fields) and `pTimingInfo`. It carries **no operating-point array and
//! no decoder-model fields** in ash 0.38, so operating points (cros always
//! selects point 0) and decoder-model/buffer-removal values need no mirror;
//! decoder-model sequences are already rejected by `av1.rs`'s panic guard.
//!
//! `StdVideoDecodeAV1PictureInfo` needed the Phase-1 mirror widened (all from
//! cros fields the parser already parses â€” see `types.rs`/`av1.rs`): the misc
//! picture flags (`use_superres`, filter/motion switchables, `reference_select`,
//! `skip_mode_present`, `delta_q/lf_*`, segmentation and loop-restoration
//! flags, `buffer_removal_time_present_flag` â€” the std struct carries only the
//! flag), `interpolation_filter`/`TxMode`/`SkipModeFrame`/`coded_denom`,
//! `ref_frame_sign_bias` per reference name, the whole `pQuantization` deltas,
//! and the `pLoopFilter`/`pSegmentation`/`pCDEF`/`pLoopRestoration`/
//! `pGlobalMotion`/`pFilmGrain` sub-structs. `pTileInfo` was already mirrored.
//! `OrderHints[8]` comes from the parser's pre-refresh slot snapshot.
//!
//! The one std field cros computes but does not expose is `expectedFrameId[8]`
//! (a local in cros's frame-id check, never stored on its frame header).
//! Sequences signalling `frame_id_numbers_present_flag` therefore refuse
//! `BadParams` at open naming `expectedFrameId` â€” never zero-guessed. With
//! frame ids absent the spec value is all-zero, which is what is sent.
//!
//! `StdVideoDecodeAV1ReferenceInfo` per DPB slot comes from this module's
//! slot mirror: the reference frame's `frame_type`, order hint and saved
//! order hints plus its `disable_frame_end_update_cdf`/`segmentation_enabled`
//! flags are recorded when the reference was refreshed; `RefFrameSignBias` is
//! a bitmask: active references pass the reference picture's whole stored
//! `ref_frame_sign_bias_mask`, the setup slot the current frame's mask (as
//! FFmpeg's vulkan_av1.c does).
//!
//! Bitstream packing: the frame-header OBU is packed first at offset 0
//! (`frame_header_offset`), then each standalone tile-group OBU verbatim in
//! AU order; for a frame OBU the whole OBU is the packed prefix and tile
//! groups are not packed twice. `tile_offsets`/`tile_sizes` address tile
//! *data* inside the packed buffer, in raster order.
//!
//! The `#[ignore]` GPU test at the bottom mirrors the H.264/HEVC gates and
//! must not be run on this host either â€” Vulkan decode execution here is
//! banned for this work (see `vk_decode.rs`'s header).

use std::ffi::CStr;
use std::fmt;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use vk::native::{
    StdVideoAV1CDEF, StdVideoAV1ColorConfig, StdVideoAV1ColorConfigFlags, StdVideoAV1FilmGrain,
    StdVideoAV1GlobalMotion, StdVideoAV1LoopFilter, StdVideoAV1LoopFilterFlags,
    StdVideoAV1LoopRestoration, StdVideoAV1Quantization, StdVideoAV1QuantizationFlags,
    StdVideoAV1Segmentation, StdVideoAV1SequenceHeader, StdVideoAV1SequenceHeaderFlags,
    StdVideoAV1TileInfo, StdVideoAV1TileInfoFlags, StdVideoAV1TimingInfo,
    StdVideoAV1TimingInfoFlags, StdVideoDecodeAV1PictureInfo, StdVideoDecodeAV1PictureInfoFlags,
    StdVideoDecodeAV1ReferenceInfo, StdVideoDecodeAV1ReferenceInfoFlags,
};

use super::types::{Av1FrameInfo, Av1FrameType, Av1PictureInfo, Av1SeqParams};
use super::vk_common::{
    self, DecodeSubmitTarget, OpenedSource, OpenedVideoDevice, OwnedOpenGuard, PicturePoolParams,
    QueueSubmitCtx, ReadbackParams, SessionDropHandles, SubmitScratch, format_features_refused,
};
use super::vk_decode::{
    BitstreamSink, DecodeRingSlot, DecodedPicture, DeviceGuard, DeviceOwnership, FreeList,
    MappedSlice, OpenSource, OutputLease, OutputMode, PictureSlot, Probe, RingTracker,
    SemaphoreGuard, SessionOpenGuard, SessionOpenParts, SharedDevice, SlotPool, VkDecodeError,
    WAIT, copy_queue_family, dpb_slot_cap, fill_begin_reference_slots,
    format_optimal_features, layered_dpb_required, next_session_generation,
    output_usage_with_storage, padded_bitstream_size, probe_device_general,
    probe_formats_for_profile,
};

/// Device extensions an owned AV1 session is created with.
const EXTENSIONS_AV1: [&CStr; 3] = [
    c"VK_KHR_video_queue",
    c"VK_KHR_video_decode_queue",
    c"VK_KHR_video_decode_av1",
];

/// AV1 reference slots (`NUM_REF_FRAMES`): the sequence header signals no
/// `max_dpb`, so the DPB need is the fixed 8 reference slots, clamped to the
/// probed device limits at open (the HEVC session's clamp shape).
const NUM_REF_SLOTS: u32 = 8;

/// Distinct DPB references an AV1 picture can name at once (the seven
/// reference names LAST..ALTREF2): the active-reference floor an open must
/// guarantee, mirroring the H.264 session's refuse-below-SPS-need policy.
const MAX_DISTINCT_REFERENCES: u32 = 7;

/// The `maxActiveReferencePictures` a session created with the probed caps
/// would carry (the open's clamp, mirrored exactly), refused visibly when it
/// falls below the distinct references AV1 needs. Pure.
fn av1_active_limit(
    probe_max_active: u32,
    probe_max_dpb_slots: u32,
    needed_dpb: u32,
) -> Result<u32> {
    let slots = (needed_dpb + 1).clamp(1, dpb_slot_cap(probe_max_dpb_slots));
    let active = needed_dpb.clamp(1, probe_max_active.max(1)).min(slots);
    let required = needed_dpb.min(MAX_DISTINCT_REFERENCES);
    if active < required {
        return unsupported(format!(
            "the device offers maxActiveReferencePictures={probe_max_active} and \
             maxDpbSlots={probe_max_dpb_slots} (effective active {active}), below \
             AV1's {required} distinct references"
        ));
    }
    Ok(active)
}

/// Whether a picture's distinct reference DPB set exceeds the session's
/// stored active-reference limit. Pure.
fn distinct_refs_over_limit(distinct: usize, limit: u32) -> bool {
    distinct > limit as usize
}

/// Why an AV1 Vulkan Video session could not be opened or a picture could not
/// be decoded. Mirrors `vk_decode_hevc::VkHevcDecodeError`'s shape.
#[derive(Clone, Debug, PartialEq)]
pub enum VkAv1DecodeError {
    /// The loader, device, extension set or capability flags do not offer this session.
    Unsupported(String),
    /// A Vulkan call failed.
    Vulkan(vk::Result),
    /// Session parameters this phase refuses (not 8-/10-bit 4:2:0, unmirrored
    /// fields a struct needs).
    BadParams(&'static str),
    /// The picture's sequence identity differs from the session's open-time
    /// sequence: a fresh session would accept this picture. Kept distinct from
    /// [`Self::BadParams`] so the pipeline can classify a rebuild without
    /// matching on the message text; the Display text is the same refusal
    /// wording `BadParams` carried.
    ParameterChange(&'static str),
    /// A picture (a reference name, or a `show_existing_frame`'s
    /// `frame_to_show_map_idx`) names an AV1 slot this session never
    /// refreshed: the access unit carrying it was dropped or never decoded.
    /// Fatal to the session (the pipeline falls back visibly); nothing was
    /// submitted and no mirror/DPB state changed.
    MissingReference,
    /// Every output image is leased to a presenter-held picture: the caller
    /// drops this access unit (counted) and retries with the next one.
    /// Nothing was decoded or marked in the slot mirror.
    PipelineFull,
    /// The timeline semaphore did not reach the picture's value within [`WAIT`].
    Timeout,
    /// The submission fence did not signal within [`WAIT`].
    FenceTimeout,
    /// A size computation overflowed.
    Overflow,
    /// Every DPB image is still referenced by a non-refreshed AV1 slot:
    /// nothing may be allocated for the current picture's refresh.
    DpbExhausted,
}

impl fmt::Display for VkAv1DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "unsupported: {why}"),
            Self::Vulkan(result) => write!(f, "Vulkan call failed: {result}"),
            Self::BadParams(why) | Self::ParameterChange(why) => {
                write!(f, "session parameters refused: {why}")
            }
            Self::MissingReference => write!(
                f,
                "a referenced AV1 slot was never refreshed in this session \
                 (the access unit carrying it was dropped or never decoded)"
            ),
            Self::PipelineFull => write!(f, "every output image is leased to a shown picture"),
            Self::Timeout => write!(f, "timeline semaphore wait timed out after {WAIT:?}"),
            Self::FenceTimeout => write!(f, "submission fence wait timed out after {WAIT:?}"),
            Self::Overflow => write!(f, "size computation overflowed"),
            Self::DpbExhausted => {
                write!(
                    f,
                    "AV1 DPB exhausted: every image is held by a non-refreshed reference slot"
                )
            }
        }
    }
}

impl std::error::Error for VkAv1DecodeError {}

impl From<vk::Result> for VkAv1DecodeError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

impl From<VkDecodeError> for VkAv1DecodeError {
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

type Result<T> = std::result::Result<T, VkAv1DecodeError>;

fn bad<T>(why: &'static str) -> Result<T> {
    Err(VkAv1DecodeError::BadParams(why))
}

fn unsupported<T>(why: impl Into<String>) -> Result<T> {
    Err(VkAv1DecodeError::Unsupported(why.into()))
}

/// The session-parameter checks every open runs first: 8- or 10-bit 4:2:0
/// (the presenter samples the two-plane image of that depth) or 8-/10-bit
/// 4:4:4 at sequence profile 1 (`subsampling_x == subsampling_y == 0`; the
/// presenter samples the two-plane 4:4:4 image of that depth), a usable
/// coded extent, a std-mappable profile, and no frame-id numbers
/// (`expectedFrameId` is not exposed by cros â€” module header). 12-bit, mono,
/// 4:2:2, profile-2 and 4:4:4 outside profile 1 are refused, never copied.
fn open_params(params: &Av1SeqParams) -> Result<(vk::Extent2D, u32)> {
    let is_420 = params.chroma_subsampling_x && params.chroma_subsampling_y;
    let is_444 =
        params.seq_profile == 1 && !params.chroma_subsampling_x && !params.chroma_subsampling_y;
    if !matches!(params.bit_depth, 8 | 10) || params.mono_chrome || !(is_420 || is_444) {
        return bad(
            "only 8- or 10-bit 4:2:0 AV1 (any profile) and 8-/10-bit 4:4:4 AV1 \
             profile 1 open in the native Vulkan session (12-bit, mono, 4:2:2, \
             profile 2 and other 4:4:4 are refused here)",
        );
    }
    if params.seq_profile > 2 {
        return bad("AV1 seq_profile has no StdVideoAV1Profile equivalent in this phase");
    }
    if params.max_frame_width == 0
        || params.max_frame_height == 0
        || params.max_frame_width > 0x1_0000
        || params.max_frame_height > 0x1_0000
    {
        return bad("AV1 max_frame_width_minus_1/max_frame_height_minus_1 out of u16 range");
    }
    Ok((
        vk::Extent2D {
            width: params.max_frame_width,
            height: params.max_frame_height,
        },
        NUM_REF_SLOTS,
    ))
}

/// The session coded extent for one probed device: the sequence maximum
/// extent rounded UP to the device's `pictureAccessGranularity` (the session
/// extent, the picture-image extents and every picture-resource
/// `codedExtent` use the rounded value; the render crop is unchanged),
/// mirroring `vk_decode::align_coded_extent` and the HEVC session's
/// `hevc_session_extent`. `None` refuses the device when the rounded extent
/// falls outside probed `[min, max]`. Without the rounding a sequence
/// maximum like 1920x1080 need not be a multiple of the granularity, and a
/// picture resource bound at that extent need not be one the driver decodes
/// into.
fn av1_session_extent(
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

/// Narrowing conversions into the std structs' field widths; values the
/// syntax can signal fit, anything wider refuses by name instead of wrapping.
fn u8_of(value: u32, why: &'static str) -> Result<u8> {
    u8::try_from(value).map_err(|_| VkAv1DecodeError::BadParams(why))
}

fn u16_of(value: u32, why: &'static str) -> Result<u16> {
    u16::try_from(value).map_err(|_| VkAv1DecodeError::BadParams(why))
}

fn i8_of(value: i32, why: &'static str) -> Result<i8> {
    i8::try_from(value).map_err(|_| VkAv1DecodeError::BadParams(why))
}

/// Raw AV1 frame-type discriminant (std order matches the mirror's).
fn frame_type_raw(frame_type: Av1FrameType) -> u8 {
    match frame_type {
        Av1FrameType::KeyFrame => 0,
        Av1FrameType::InterFrame => 1,
        Av1FrameType::IntraOnlyFrame => 2,
        Av1FrameType::SwitchFrame => 3,
    }
}

/// The std `OrderHints[8]`: the low byte of each named AV1 reference's order
/// hint (`INTRA_FRAME = 0`, `LAST_FRAME = 1`..`ALTREF_FRAME = 7`).
fn order_hints_u8(frame: &Av1FrameInfo) -> [u8; 8] {
    std::array::from_fn(|name| frame.order_hints[name] as u8)
}

/// A frame's `ref_frame_sign_bias[8]` packed as a bitmask (bit per AV1
/// reference name: bit 0 `INTRA_FRAME` stays 0, bits 1..=7 are
/// `LAST_FRAME..ALTREF_FRAME`), stored on the refreshed slot entry at
/// `apply_refresh`.
fn sign_bias_mask(frame: &Av1FrameInfo) -> u8 {
    frame
        .ref_frame_sign_bias
        .iter()
        .enumerate()
        .skip(1)
        .fold(
            0u8,
            |mask, (name, &bias)| if bias { mask | (1 << name) } else { mask },
        )
}

/// One active reference's std reference info from its tracked slot entry.
/// `RefFrameSignBias` is the entry's whole stored mask (bit i = that picture's
/// `RefFrameSignBias[i]`), exactly as FFmpeg passes each reference picture's
/// `ref_frame_sign_bias_mask` — never a single extracted bit.
fn build_reference_info(entry: &Av1SlotEntry) -> StdVideoDecodeAV1ReferenceInfo {
    let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeAV1ReferenceInfoFlags>() };
    flags.set_disable_frame_end_update_cdf(u32::from(entry.disable_frame_end_update_cdf));
    flags.set_segmentation_enabled(u32::from(entry.segmentation_enabled));
    StdVideoDecodeAV1ReferenceInfo {
        flags,
        frame_type: entry.frame_type,
        RefFrameSignBias: entry.ref_frame_sign_bias_mask,
        OrderHint: entry.order_hint as u8,
        SavedOrderHints: entry.saved_order_hints,
    }
}

/// The setup reference slot's std reference info for the current picture: the
/// same fields `Av1SlotMirror::apply_refresh` stores for a refreshed slot, with
/// the current frame's whole sign-bias mask (FFmpeg's setup-slot convention).
fn build_setup_reference_info(frame: &Av1FrameInfo) -> StdVideoDecodeAV1ReferenceInfo {
    let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeAV1ReferenceInfoFlags>() };
    flags.set_disable_frame_end_update_cdf(u32::from(frame.disable_frame_end_update_cdf));
    flags.set_segmentation_enabled(u32::from(frame.segmentation.segmentation_enabled));
    StdVideoDecodeAV1ReferenceInfo {
        flags,
        frame_type: frame_type_raw(frame.frame_type),
        RefFrameSignBias: sign_bias_mask(frame),
        OrderHint: frame.order_hint as u8,
        SavedOrderHints: order_hints_u8(frame),
    }
}

/// The sequence header in std shape, owned stably behind a `Box` so the
/// `pColorConfig`/`pTimingInfo` pointers stay valid for the session's life.
/// Pointers are fixed up once by [`OwnedStdAv1Params::fixup`].
struct OwnedStdAv1Params {
    seq: StdVideoAV1SequenceHeader,
    color_config: StdVideoAV1ColorConfig,
    timing_info: Option<StdVideoAV1TimingInfo>,
}

impl OwnedStdAv1Params {
    /// Mirrors `params` into the std structs. Every field ash 0.38 carries is
    /// filled from the mirror (module header audit); the timing pointer stays
    /// null exactly when timing info is absent, and a flag/data mismatch
    /// refuses instead of guessing which side is right.
    fn build(params: &Av1SeqParams) -> Result<Box<Self>> {
        if params.timing_info_present_flag != params.timing_info.is_some() {
            return bad(
                "AV1 timing_info_present_flag and timing_info disagree in the mirrored \
                 sequence parameters (cannot build StdVideoAV1TimingInfo)",
            );
        }
        let mut seq_flags = unsafe { std::mem::zeroed::<StdVideoAV1SequenceHeaderFlags>() };
        seq_flags.set_still_picture(u32::from(params.still_picture));
        seq_flags.set_reduced_still_picture_header(u32::from(params.reduced_still_picture_header));
        seq_flags.set_use_128x128_superblock(u32::from(params.use_128x128_superblock));
        seq_flags.set_enable_filter_intra(u32::from(params.enable_filter_intra));
        seq_flags.set_enable_intra_edge_filter(u32::from(params.enable_intra_edge_filter));
        seq_flags.set_enable_interintra_compound(u32::from(params.enable_interintra_compound));
        seq_flags.set_enable_masked_compound(u32::from(params.enable_masked_compound));
        seq_flags.set_enable_warped_motion(u32::from(params.enable_warped_motion));
        seq_flags.set_enable_dual_filter(u32::from(params.enable_dual_filter));
        seq_flags.set_enable_order_hint(u32::from(params.enable_order_hint));
        seq_flags.set_enable_jnt_comp(u32::from(params.enable_jnt_comp));
        seq_flags.set_enable_ref_frame_mvs(u32::from(params.enable_ref_frame_mvs));
        seq_flags
            .set_frame_id_numbers_present_flag(u32::from(params.frame_id_numbers_present_flag));
        seq_flags.set_enable_superres(u32::from(params.enable_superres));
        seq_flags.set_enable_cdef(u32::from(params.enable_cdef));
        seq_flags.set_enable_restoration(u32::from(params.enable_restoration));
        seq_flags.set_film_grain_params_present(u32::from(params.film_grain_params_present));
        seq_flags.set_timing_info_present_flag(u32::from(params.timing_info_present_flag));
        seq_flags.set_initial_display_delay_present_flag(u32::from(
            params.initial_display_delay_present_flag,
        ));
        // With order hints disabled the bitstream signals no width; the std
        // field is then unused and reads 0 (the enable flag above says so).
        let order_hint_bits_minus_1 = if params.order_hint_bits > 0 {
            u8_of(
                u32::try_from(params.order_hint_bits - 1).map_err(|_| {
                    VkAv1DecodeError::BadParams("AV1 order_hint_bits_minus_1 out of u8 range")
                })?,
                "AV1 order_hint_bits_minus_1 out of u8 range",
            )?
        } else if params.enable_order_hint {
            return bad("AV1 enable_order_hint set with zero order_hint_bits");
        } else {
            0
        };
        let mut color_flags = unsafe { std::mem::zeroed::<StdVideoAV1ColorConfigFlags>() };
        color_flags.set_mono_chrome(u32::from(params.mono_chrome));
        color_flags.set_color_range(u32::from(params.color_range));
        color_flags.set_separate_uv_delta_q(u32::from(params.separate_uv_delta_q));
        color_flags
            .set_color_description_present_flag(u32::from(params.color_description_present_flag));
        let timing_info = params.timing_info.as_ref().map(|timing| {
            let mut flags = unsafe { std::mem::zeroed::<StdVideoAV1TimingInfoFlags>() };
            flags.set_equal_picture_interval(u32::from(timing.equal_picture_interval));
            StdVideoAV1TimingInfo {
                flags,
                num_units_in_display_tick: timing.num_units_in_display_tick,
                time_scale: timing.time_scale,
                num_ticks_per_picture_minus_1: timing.num_ticks_per_picture_minus_1,
            }
        });
        let owned = Self {
            seq: StdVideoAV1SequenceHeader {
                flags: seq_flags,
                seq_profile: u32::from(params.seq_profile),
                frame_width_bits_minus_1: params.frame_width_bits_minus_1,
                frame_height_bits_minus_1: params.frame_height_bits_minus_1,
                max_frame_width_minus_1: u16_of(
                    params.max_frame_width - 1,
                    "AV1 max_frame_width_minus_1 out of u16 range",
                )?,
                max_frame_height_minus_1: u16_of(
                    params.max_frame_height - 1,
                    "AV1 max_frame_height_minus_1 out of u16 range",
                )?,
                delta_frame_id_length_minus_2: u8_of(
                    params.delta_frame_id_length_minus_2,
                    "AV1 delta_frame_id_length_minus_2 out of u8 range",
                )?,
                additional_frame_id_length_minus_1: u8_of(
                    params.additional_frame_id_length_minus_1,
                    "AV1 additional_frame_id_length_minus_1 out of u8 range",
                )?,
                order_hint_bits_minus_1,
                seq_force_integer_mv: u8_of(
                    params.seq_force_integer_mv,
                    "AV1 seq_force_integer_mv out of u8 range",
                )?,
                seq_force_screen_content_tools: u8_of(
                    params.seq_force_screen_content_tools,
                    "AV1 seq_force_screen_content_tools out of u8 range",
                )?,
                reserved1: [0; 5],
                pColorConfig: ptr::null(),
                pTimingInfo: ptr::null(),
            },
            color_config: StdVideoAV1ColorConfig {
                flags: color_flags,
                BitDepth: u8_of(params.bit_depth, "AV1 bit_depth out of u8 range")?,
                subsampling_x: u8::from(params.chroma_subsampling_x),
                subsampling_y: u8::from(params.chroma_subsampling_y),
                reserved1: 0,
                color_primaries: u32::from(params.color_primaries),
                transfer_characteristics: u32::from(params.transfer_characteristics),
                matrix_coefficients: u32::from(params.matrix_coefficients),
                chroma_sample_position: u32::from(params.chroma_sample_position),
            },
            timing_info,
        };
        // Box first, fix up second: the internal pointers must address the
        // boxed allocation, never the stack local they were built in.
        let mut boxed = Box::new(owned);
        boxed.fixup();
        Ok(boxed)
    }

    /// Points `pColorConfig`/`pTimingInfo` at this struct's own fields. Call
    /// once the struct is behind its final `Box`.
    fn fixup(&mut self) {
        self.seq.pColorConfig = ptr::from_ref(&self.color_config);
        self.seq.pTimingInfo = self.timing_info.as_ref().map_or(ptr::null(), ptr::from_ref);
    }
}

/// One picture's std decode structs, owned behind a `Box` for the submit:
/// the tile-info arrays live in heap vectors, the sub-structs inline, and
/// [`OwnedStdAv1Picture::fixup`] wires the pointers once boxed. The three
/// `link_*` bools record which optional pointers the picture wants (CDEF and
/// loop restoration follow their sequence enables; film grain follows
/// `apply_grain || update_grain`).
struct OwnedStdAv1Picture {
    picture: StdVideoDecodeAV1PictureInfo,
    tile_info: StdVideoAV1TileInfo,
    mi_col_starts: Vec<u16>,
    mi_row_starts: Vec<u16>,
    width_in_sbs_minus_1: Vec<u16>,
    height_in_sbs_minus_1: Vec<u16>,
    quantization: StdVideoAV1Quantization,
    segmentation: StdVideoAV1Segmentation,
    loop_filter: StdVideoAV1LoopFilter,
    cdef: StdVideoAV1CDEF,
    loop_restoration: StdVideoAV1LoopRestoration,
    global_motion: StdVideoAV1GlobalMotion,
    film_grain: StdVideoAV1FilmGrain,
    link_cdef: bool,
    link_restoration: bool,
    link_film_grain: bool,
}

impl OwnedStdAv1Picture {
    /// Mirrors `info` into the std structs (module header audit). Refusals
    /// name the exact field that cannot be represented.
    fn build(info: &Av1PictureInfo) -> Result<Box<Self>> {
        let frame = &info.frame;
        let params = &info.params;
        let tile = &frame.tile_info;
        let u16_array = |values: &[u32], why: &'static str| -> Result<Vec<u16>> {
            values.iter().map(|&value| u16_of(value, why)).collect()
        };
        let mi_col_starts = u16_array(&tile.mi_col_starts, "AV1 tile mi_col_starts exceed u16")?;
        let mi_row_starts = u16_array(&tile.mi_row_starts, "AV1 tile mi_row_starts exceed u16")?;
        let width_in_sbs_minus_1 = u16_array(
            &tile.width_in_sbs_minus_1,
            "AV1 tile width_in_sbs_minus_1 exceeds u16",
        )?;
        let height_in_sbs_minus_1 = u16_array(
            &tile.height_in_sbs_minus_1,
            "AV1 tile height_in_sbs_minus_1 exceeds u16",
        )?;
        let mut tile_flags = unsafe { std::mem::zeroed::<StdVideoAV1TileInfoFlags>() };
        tile_flags.set_uniform_tile_spacing_flag(u32::from(tile.uniform_tile_spacing_flag));
        let tile_info = StdVideoAV1TileInfo {
            flags: tile_flags,
            TileCols: u8_of(
                tile.tile_cols,
                "AV1 tile_cols exceeds StdVideoAV1TileInfo u8",
            )?,
            TileRows: u8_of(
                tile.tile_rows,
                "AV1 tile_rows exceeds StdVideoAV1TileInfo u8",
            )?,
            context_update_tile_id: u16_of(
                tile.context_update_tile_id,
                "AV1 context_update_tile_id exceeds u16",
            )?,
            // Std carries bytes-1; a zero byte count (single tile, no size
            // fields) reads 0.
            tile_size_bytes_minus_1: if tile.tile_size_bytes == 0 {
                0
            } else {
                u8_of(
                    tile.tile_size_bytes - 1,
                    "AV1 tile_size_bytes_minus_1 exceeds u8",
                )?
            },
            reserved1: [0; 7],
            pMiColStarts: ptr::null(),
            pMiRowStarts: ptr::null(),
            pWidthInSbsMinus1: ptr::null(),
            pHeightInSbsMinus1: ptr::null(),
        };
        let mut quant_flags = unsafe { std::mem::zeroed::<StdVideoAV1QuantizationFlags>() };
        quant_flags.set_using_qmatrix(u32::from(frame.using_qmatrix));
        quant_flags.set_diff_uv_delta(u32::from(frame.diff_uv_delta));
        let quantization = StdVideoAV1Quantization {
            flags: quant_flags,
            base_q_idx: u8_of(frame.base_q_idx, "AV1 base_q_idx exceeds u8")?,
            DeltaQYDc: i8_of(frame.delta_q_y_dc, "AV1 delta_q_y_dc out of i8 range")?,
            DeltaQUDc: i8_of(frame.delta_q_u_dc, "AV1 delta_q_u_dc out of i8 range")?,
            DeltaQUAc: i8_of(frame.delta_q_u_ac, "AV1 delta_q_u_ac out of i8 range")?,
            DeltaQVDc: i8_of(frame.delta_q_v_dc, "AV1 delta_q_v_dc out of i8 range")?,
            DeltaQVAc: i8_of(frame.delta_q_v_ac, "AV1 delta_q_v_ac out of i8 range")?,
            qm_y: u8_of(frame.qm_y, "AV1 qm_y exceeds u8")?,
            qm_u: u8_of(frame.qm_u, "AV1 qm_u exceeds u8")?,
            qm_v: u8_of(frame.qm_v, "AV1 qm_v exceeds u8")?,
        };
        // FeatureEnabled packs one bitmask byte per segment (bit f = feature f).
        let mut feature_enabled = [0u8; 8];
        let mut feature_data = [[0i16; 8]; 8];
        for segment in 0..8 {
            feature_enabled[segment] = frame.segmentation.feature_enabled[segment]
                .iter()
                .enumerate()
                .fold(
                    0u8,
                    |mask, (feature, &enabled)| {
                        if enabled { mask | (1 << feature) } else { mask }
                    },
                );
            feature_data[segment] = frame.segmentation.feature_data[segment];
        }
        let segmentation = StdVideoAV1Segmentation {
            FeatureEnabled: feature_enabled,
            FeatureData: feature_data,
        };
        let mut loop_flags = unsafe { std::mem::zeroed::<StdVideoAV1LoopFilterFlags>() };
        loop_flags
            .set_loop_filter_delta_enabled(u32::from(frame.loop_filter.loop_filter_delta_enabled));
        loop_flags
            .set_loop_filter_delta_update(u32::from(frame.loop_filter.loop_filter_delta_update));
        let loop_filter = StdVideoAV1LoopFilter {
            flags: loop_flags,
            loop_filter_level: frame.loop_filter.loop_filter_level,
            loop_filter_sharpness: frame.loop_filter.loop_filter_sharpness,
            // The parser carries no `update_ref_delta`/`update_mode_delta`
            // (distinct AV1 syntax from `loop_filter_delta_enabled`/`update`
            // above, which stay in the flags): both stay 0, as FFmpeg leaves
            // them, rather than mirroring the delta-enabled flags into them.
            update_ref_delta: 0,
            loop_filter_ref_deltas: frame.loop_filter.loop_filter_ref_deltas,
            update_mode_delta: 0,
            loop_filter_mode_deltas: frame.loop_filter.loop_filter_mode_deltas,
        };
        let link_cdef = params.enable_cdef;
        let cdef = if link_cdef {
            let damping_minus_3 =
                frame
                    .cdef
                    .cdef_damping
                    .checked_sub(3)
                    .ok_or(VkAv1DecodeError::BadParams(
                        "AV1 cdef_damping below 3 (the parser stores damping+3; \
                     cdef_damping_minus_3 cannot be built)",
                    ))?;
            let to_u8s = |values: &[u32; 8], why: &'static str| -> Result<[u8; 8]> {
                let mut out = [0u8; 8];
                for (slot, &value) in out.iter_mut().zip(values.iter()) {
                    *slot = u8_of(value, why)?;
                }
                Ok(out)
            };
            // `cros-codecs` expands coded secondary CDEF strength `3` to `4`
            // (parser.rs:2654-2666); Vulkan `StdVideoAV1CDEF` expects the raw
            // 2-bit bitstream syntax element (0..=3).
            let to_sec_u8s = |values: &[u32; 8], why: &'static str| -> Result<[u8; 8]> {
                let mut out = [0u8; 8];
                for (slot, &value) in out.iter_mut().zip(values.iter()) {
                    let coded = if value == 4 { 3 } else { value };
                    *slot = u8_of(coded, why)?;
                }
                Ok(out)
            };
            StdVideoAV1CDEF {
                cdef_damping_minus_3: u8_of(
                    damping_minus_3,
                    "AV1 cdef_damping_minus_3 exceeds u8",
                )?,
                cdef_bits: u8_of(frame.cdef.cdef_bits, "AV1 cdef_bits exceeds u8")?,
                cdef_y_pri_strength: to_u8s(
                    &frame.cdef.cdef_y_pri_strength,
                    "AV1 cdef_y_pri_strength exceeds u8",
                )?,
                cdef_y_sec_strength: to_sec_u8s(
                    &frame.cdef.cdef_y_sec_strength,
                    "AV1 cdef_y_sec_strength exceeds u8",
                )?,
                cdef_uv_pri_strength: to_u8s(
                    &frame.cdef.cdef_uv_pri_strength,
                    "AV1 cdef_uv_pri_strength exceeds u8",
                )?,
                cdef_uv_sec_strength: to_sec_u8s(
                    &frame.cdef.cdef_uv_sec_strength,
                    "AV1 cdef_uv_sec_strength exceeds u8",
                )?,
            }
        } else {
            StdVideoAV1CDEF {
                cdef_damping_minus_3: 0,
                cdef_bits: 0,
                cdef_y_pri_strength: [0; 8],
                cdef_y_sec_strength: [0; 8],
                cdef_uv_pri_strength: [0; 8],
                cdef_uv_sec_strength: [0; 8],
            }
        };
        let link_restoration = params.enable_restoration;
        let loop_restoration = StdVideoAV1LoopRestoration {
            FrameRestorationType: frame.loop_restoration.frame_restoration_type,
            LoopRestorationSize: frame.loop_restoration.loop_restoration_size,
        };
        let mut gm_type = [0u8; 8];
        for (slot, &value) in gm_type.iter_mut().zip(frame.global_motion.gm_type.iter()) {
            *slot = u8_of(value, "AV1 gm_type exceeds u8")?;
        }
        let global_motion = StdVideoAV1GlobalMotion {
            GmType: gm_type,
            gm_params: frame.global_motion.gm_params,
        };
        let grain = &frame.film_grain;
        let link_film_grain = grain.apply_grain || grain.update_grain;
        let film_grain = if link_film_grain {
            if usize::from(grain.num_y_points) > 14
                || usize::from(grain.num_cb_points) > 10
                || usize::from(grain.num_cr_points) > 10
            {
                return bad(
                    "AV1 film grain point counts exceed the StdVideoAV1FilmGrain arrays \
                     (num_y_points>14 or num_cb/cr_points>10) and cannot be built",
                );
            }
            let mut flags = unsafe { std::mem::zeroed::<vk::native::StdVideoAV1FilmGrainFlags>() };
            flags.set_chroma_scaling_from_luma(u32::from(grain.chroma_scaling_from_luma));
            flags.set_overlap_flag(u32::from(grain.overlap_flag));
            flags.set_clip_to_restricted_range(u32::from(grain.clip_to_restricted_range));
            flags.set_update_grain(u32::from(grain.update_grain));
            let mut point_y_value = [0u8; 14];
            let mut point_y_scaling = [0u8; 14];
            point_y_value[..usize::from(grain.num_y_points)]
                .copy_from_slice(&grain.point_y_value[..usize::from(grain.num_y_points)]);
            point_y_scaling[..usize::from(grain.num_y_points)]
                .copy_from_slice(&grain.point_y_scaling[..usize::from(grain.num_y_points)]);
            let mut point_cb_value = [0u8; 10];
            let mut point_cb_scaling = [0u8; 10];
            point_cb_value[..usize::from(grain.num_cb_points)]
                .copy_from_slice(&grain.point_cb_value[..usize::from(grain.num_cb_points)]);
            point_cb_scaling[..usize::from(grain.num_cb_points)]
                .copy_from_slice(&grain.point_cb_scaling[..usize::from(grain.num_cb_points)]);
            let mut point_cr_value = [0u8; 10];
            let mut point_cr_scaling = [0u8; 10];
            point_cr_value[..usize::from(grain.num_cr_points)]
                .copy_from_slice(&grain.point_cr_value[..usize::from(grain.num_cr_points)]);
            point_cr_scaling[..usize::from(grain.num_cr_points)]
                .copy_from_slice(&grain.point_cr_scaling[..usize::from(grain.num_cr_points)]);
            let mut ar_y = [0i8; 24];
            for (slot, &value) in ar_y.iter_mut().zip(grain.ar_coeffs_y_plus_128.iter()) {
                *slot = value as i8;
            }
            let mut ar_cb = [0i8; 25];
            for (slot, &value) in ar_cb.iter_mut().zip(grain.ar_coeffs_cb_plus_128.iter()) {
                *slot = value as i8;
            }
            let mut ar_cr = [0i8; 25];
            for (slot, &value) in ar_cr.iter_mut().zip(grain.ar_coeffs_cr_plus_128.iter()) {
                *slot = value as i8;
            }
            StdVideoAV1FilmGrain {
                flags,
                grain_scaling_minus_8: grain.grain_scaling_minus_8,
                ar_coeff_lag: grain.ar_coeff_lag,
                ar_coeff_shift_minus_6: grain.ar_coeff_shift_minus_6,
                grain_scale_shift: grain.grain_scale_shift,
                grain_seed: grain.grain_seed,
                film_grain_params_ref_idx: grain.film_grain_params_ref_idx,
                num_y_points: grain.num_y_points,
                point_y_value,
                point_y_scaling,
                num_cb_points: grain.num_cb_points,
                point_cb_value,
                point_cb_scaling,
                num_cr_points: grain.num_cr_points,
                point_cr_value,
                point_cr_scaling,
                ar_coeffs_y_plus_128: ar_y,
                ar_coeffs_cb_plus_128: ar_cb,
                ar_coeffs_cr_plus_128: ar_cr,
                cb_mult: grain.cb_mult,
                cb_luma_mult: grain.cb_luma_mult,
                cb_offset: grain.cb_offset,
                cr_mult: grain.cr_mult,
                cr_luma_mult: grain.cr_luma_mult,
                cr_offset: grain.cr_offset,
            }
        } else {
            unsafe { std::mem::zeroed::<StdVideoAV1FilmGrain>() }
        };
        let coded_denom = if frame.use_superres {
            // `cros-codecs` adds `SUPERRES_DENOM_MIN = 9` (parser.rs:1540);
            // the 3-bit bitstream syntax element `coded_denom` is `0..=7`.
            let coded = frame
                .superres_denom
                .checked_sub(9)
                .ok_or(VkAv1DecodeError::BadParams(
                    "AV1 superres_denom below 9 (coded_denom cannot be built)",
                ))?;
            if coded > 7 {
                return Err(VkAv1DecodeError::BadParams(
                    "AV1 coded_denom exceeds 3-bit range (0..=7)",
                ));
            }
            coded as u8
        } else {
            0
        };
        let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeAV1PictureInfoFlags>() };
        flags.set_error_resilient_mode(u32::from(frame.error_resilient_mode));
        flags.set_disable_cdf_update(u32::from(frame.disable_cdf_update));
        flags.set_use_superres(u32::from(frame.use_superres));
        flags.set_render_and_frame_size_different(u32::from(frame.render_and_frame_size_different));
        flags.set_allow_screen_content_tools(frame.allow_screen_content_tools);
        flags.set_is_filter_switchable(u32::from(frame.is_filter_switchable));
        flags.set_force_integer_mv(frame.force_integer_mv);
        flags.set_frame_size_override_flag(u32::from(frame.frame_size_override_flag));
        flags.set_buffer_removal_time_present_flag(u32::from(
            frame.buffer_removal_time_present_flag,
        ));
        flags.set_allow_intrabc(u32::from(frame.allow_intrabc));
        flags.set_frame_refs_short_signaling(u32::from(frame.frame_refs_short_signaling));
        flags.set_allow_high_precision_mv(u32::from(frame.allow_high_precision_mv));
        flags.set_is_motion_mode_switchable(u32::from(frame.is_motion_mode_switchable));
        flags.set_use_ref_frame_mvs(u32::from(frame.use_ref_frame_mvs));
        flags.set_disable_frame_end_update_cdf(u32::from(frame.disable_frame_end_update_cdf));
        flags.set_allow_warped_motion(u32::from(frame.allow_warped_motion));
        flags.set_reduced_tx_set(u32::from(frame.reduced_tx_set));
        flags.set_reference_select(u32::from(frame.reference_select));
        flags.set_skip_mode_present(u32::from(frame.skip_mode_present));
        flags.set_delta_q_present(u32::from(frame.delta_q_present));
        flags.set_delta_lf_present(u32::from(frame.loop_filter.delta_lf_present));
        flags.set_delta_lf_multi(u32::from(frame.loop_filter.delta_lf_multi));
        flags.set_segmentation_enabled(u32::from(frame.segmentation.segmentation_enabled));
        flags.set_segmentation_update_map(u32::from(frame.segmentation.segmentation_update_map));
        flags.set_segmentation_temporal_update(u32::from(
            frame.segmentation.segmentation_temporal_update,
        ));
        flags.set_segmentation_update_data(u32::from(frame.segmentation.segmentation_update_data));
        flags.set_UsesLr(u32::from(frame.loop_restoration.uses_lr));
        flags.set_usesChromaLr(u32::from(frame.loop_restoration.uses_chroma_lr));
        flags.set_apply_grain(u32::from(grain.apply_grain));
        let owned = Self {
            picture: StdVideoDecodeAV1PictureInfo {
                flags,
                frame_type: u32::from(frame_type_raw(frame.frame_type)),
                current_frame_id: frame.current_frame_id,
                OrderHint: frame.order_hint as u8,
                primary_ref_frame: u8_of(
                    frame.primary_ref_frame,
                    "AV1 primary_ref_frame exceeds u8",
                )?,
                refresh_frame_flags: u8_of(
                    frame.refresh_frame_flags,
                    "AV1 refresh_frame_flags exceeds u8",
                )?,
                reserved1: 0,
                interpolation_filter: frame.interpolation_filter,
                TxMode: frame.tx_mode,
                delta_q_res: u8_of(frame.delta_q_res, "AV1 delta_q_res exceeds u8")?,
                delta_lf_res: frame.loop_filter.delta_lf_res,
                SkipModeFrame: frame.skip_mode_frame,
                coded_denom,
                reserved2: [0; 3],
                OrderHints: order_hints_u8(frame),
                expectedFrameId: frame.expected_frame_id,
                pTileInfo: ptr::null(),
                pQuantization: ptr::null(),
                pSegmentation: ptr::null(),
                pLoopFilter: ptr::null(),
                pCDEF: ptr::null(),
                pLoopRestoration: ptr::null(),
                pGlobalMotion: ptr::null(),
                pFilmGrain: ptr::null(),
            },
            tile_info,
            mi_col_starts,
            mi_row_starts,
            width_in_sbs_minus_1,
            height_in_sbs_minus_1,
            quantization,
            segmentation,
            loop_filter,
            cdef,
            loop_restoration,
            global_motion,
            film_grain,
            link_cdef,
            link_restoration,
            link_film_grain,
        };
        let mut boxed = Box::new(owned);
        boxed.fixup();
        Ok(boxed)
    }

    /// Wires the picture-info pointers at this struct's own fields (tile
    /// arrays at their heap vectors). Call once boxed.
    fn fixup(&mut self) {
        self.tile_info.pMiColStarts = self.mi_col_starts.as_ptr();
        self.tile_info.pMiRowStarts = self.mi_row_starts.as_ptr();
        self.tile_info.pWidthInSbsMinus1 = self.width_in_sbs_minus_1.as_ptr();
        self.tile_info.pHeightInSbsMinus1 = self.height_in_sbs_minus_1.as_ptr();
        self.picture.pTileInfo = ptr::from_ref(&self.tile_info);
        self.picture.pQuantization = ptr::from_ref(&self.quantization);
        self.picture.pSegmentation = ptr::from_ref(&self.segmentation);
        self.picture.pLoopFilter = ptr::from_ref(&self.loop_filter);
        self.picture.pCDEF = if self.link_cdef {
            ptr::from_ref(&self.cdef)
        } else {
            ptr::null()
        };
        self.picture.pLoopRestoration = if self.link_restoration {
            ptr::from_ref(&self.loop_restoration)
        } else {
            ptr::null()
        };
        self.picture.pGlobalMotion = ptr::from_ref(&self.global_motion);
        self.picture.pFilmGrain = if self.link_film_grain {
            ptr::from_ref(&self.film_grain)
        } else {
            ptr::null()
        };
    }
}

/// The `VkVideoProfileInfoKHR` (+ usage-hints and AV1 chain) for `params`:
/// the sequence chroma (4:2:0, or 4:4:4 when neither subsampling flag is set
/// — the caps/format queries then only answer with 4:4:4 formats, and the
/// shared pick requires the two-plane 4:4:4 format of it), the sequence
/// depths (8 or 10 bits), the sequence profile.
/// `film_grain_support` follows the sequence flag (the probe then refuses
/// devices that cannot apply grain). Returns the usage-hints struct alongside
/// so every caller keeps the whole chain alive: chain them (then the usage
/// struct) via `profile.push_next(&mut usage).push_next(&mut av1_profile)`,
/// mirroring the H.264 session (`vk_decode::video_profile`).
fn video_profile_av1(
    params: &Av1SeqParams,
) -> Result<(
    vk::VideoProfileInfoKHR<'static>,
    vk::VideoDecodeUsageInfoKHR<'static>,
    vk::VideoDecodeAV1ProfileInfoKHR<'static>,
)> {
    let std_profile = match params.seq_profile {
        0 => vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
        1 => vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_HIGH,
        2 => vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_PROFESSIONAL,
        _ => {
            return bad("AV1 seq_profile has no StdVideoAV1Profile equivalent in this phase");
        }
    };
    let depth = match params.bit_depth {
        8 => vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
        10 => vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
        _ => {
            return bad("only 8- or 10-bit 4:2:0/4:4:4 AV1 opens in the native Vulkan session");
        }
    };
    let subsampling = if params.chroma_subsampling_x && params.chroma_subsampling_y {
        vk::VideoChromaSubsamplingFlagsKHR::TYPE_420
    } else if !params.chroma_subsampling_x && !params.chroma_subsampling_y {
        vk::VideoChromaSubsamplingFlagsKHR::TYPE_444
    } else {
        return bad(
            "only 4:2:0 or 4:4:4 AV1 opens in the native Vulkan session \
             (4:2:2 is refused here)",
        );
    };
    Ok((
        vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_AV1)
            .chroma_subsampling(subsampling)
            .luma_bit_depth(depth)
            .chroma_bit_depth(depth),
        vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::DEFAULT),
        vk::VideoDecodeAV1ProfileInfoKHR::default()
            .std_profile(std_profile)
            .film_grain_support(params.film_grain_params_present),
    ))
}

// Show-existing has no DPB copy-out: transfer copies out of a DPB-usage
// image do not return the format's specified texels on the laptop AMD
// driver (every picture, keyframe included, while hardware reference
// reads and DST output readbacks are correct), and no probed packed
// interpretation matched the lease (packed12 scored ~1% sample-for-sample
// on hint 0). FFmpeg never copies out of its DPB either: AV1
// show_existing_frame re-emits the referenced frame's DST AVFrame
// (av1dec.c) from a separate DST pool, with the session format serving
// both roles (vulkan_decode.c pictureFormat == referencePictureFormat)
// and the DPB pool created DPB-usage only (vulkan_video.c
// dpb_image_init, flags 0). This session now does the same by retaining
// an Arc<OutputLease> clone for each refreshed DPB slot (see
// Session::retained_dst): re-presenting clones that lease, so the
// presenter samples the DST image exactly like a coded picture.
/// The create flags DPB pool images are created with: the probed DPB
/// format's flags with `DISJOINT` stripped, plus `MUTABLE_FORMAT |
/// EXTENDED_USAGE` — the same shape the output pool is created with.
/// `VkVideoFormatPropertiesKHR::imageCreateFlags` reports the flags a
/// format *supports*, not a must-include set, so blindly passing the mask
/// through can create a disjoint multi-plane DPB image — and DPB images
/// here are bound with a single whole-image memory (see
/// `make_picture_image`), never the per-plane binds a disjoint image
/// requires. Transfer copies out of such a DPB image then read different
/// bytes than the hardware decoder writes and reference-reads (the laptop
/// probe: immediate setup-DPB and show-existing direct hashes wrong while
/// coded output leases stay correct). FFmpeg likewise never creates its
/// DPB pool disjoint (`libavcodec/vulkan_video.c` `dpb_image_init` passes
/// flags `0x0`, one bind, to `ff_vk_image_create`). Pure.
fn dpb_create_flags_for(probed: vk::ImageCreateFlags) -> vk::ImageCreateFlags {
    (probed | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        & !vk::ImageCreateFlags::DISJOINT
}

/// The distinct DPB images any refreshed AV1 slot currently names, in slot
/// order. A retained DST lease (see `Session::retained_dst`) is reachable
/// exactly while its DPB image appears here: `show_existing_frame`
/// resolves through a slot, never through a bare DPB index. Pure.
#[cfg(test)]
fn slot_dpb_names(mirror: &Av1SlotMirror) -> Vec<usize> {
    let mut names: Vec<usize> = Vec::new();
    for slot in 0..8 {
        if let Some(dpb) = mirror.dpb_of(slot)
            && !names.contains(&dpb)
        {
            names.push(dpb);
        }
    }
    names
}

/// The retained DPB indices a sweep must release: retained indices no
/// refreshed slot names any more (their content can never be resolved by
/// a show-existing picture again, so holding their DST slot out of the
/// output pool would only starve later decodes into `PipelineFull`).
/// Pure.
#[cfg(test)]
fn retained_dpbs_to_release(named: &[usize], retained: &[usize]) -> Vec<usize> {
    retained
        .iter()
        .copied()
        .filter(|dpb| !named.contains(dpb))
        .collect()
}

/// Releases any retained DST lease whose DPB index is no longer named by any of the 8 AV1
/// reference slots, avoiding temporary heap allocations on every decoded frame.
fn release_unnamed_retained<T>(mirror: &Av1SlotMirror, retained: &mut [Option<T>]) {
    for (dpb, entry) in retained.iter_mut().enumerate() {
        if entry.is_some() && !mirror.names_dpb(dpb) {
            *entry = None;
        }
    }
}

/// Pure per-picture submit gates that need no session: show-existing
/// pictures carry no tile data and the std struct has no show flag, so they
/// refuse visibly here (the decode submit path); `Session::decode_picture`
/// routes them to the retained-DST re-presentation before this gate. The tile grid
/// must agree with the walked tile ranges.
fn check_picture_submittable(info: &Av1PictureInfo, au_len: usize) -> Result<()> {
    if info.frame.show_existing_frame {
        return bad(
            "AV1 show_existing_frame pictures are not submitted to the Vulkan decode \
             queue (StdVideoDecodeAV1PictureInfo carries no show flag and there is no \
             tile data) â€” refused visibly",
        );
    }
    let range = &info.frame.header_obu_range;
    if range.start >= range.end || range.end > au_len {
        return bad("AV1 frame header OBU range is empty or outside the access unit");
    }
    let tiles: u32 = info
        .frame
        .tile_info
        .tile_cols
        .checked_mul(info.frame.tile_info.tile_rows)
        .ok_or(VkAv1DecodeError::BadParams(
            "AV1 tile grid overflows (tile_cols*tile_rows)",
        ))?;
    let walked: usize = info.tile_groups.iter().map(|group| group.tiles.len()).sum();
    if walked as u32 != tiles {
        return bad("AV1 tile groups do not cover the frame tile grid \
             (tile_offsets would not address every tile)");
    }
    Ok(())
}

/// The packed bitstream for one submit: header OBU first (offset 0), then
/// tile-group OBUs verbatim in AU order (a frame OBU is packed once, whole),
/// with per-tile data offsets/sizes in raster order.
struct PackedAv1 {
    tile_offsets: Vec<u32>,
    tile_sizes: Vec<u32>,
    frame_header_offset: u32,
}

/// Total byte length `pack_av1_bitstream` will append while bounds-checking OBU ranges.
fn av1_packed_len(au: &[u8], info: &Av1PictureInfo) -> Option<usize> {
    let header_range = &info.frame.header_obu_range;
    let mut total = au.get(header_range.clone())?.len();
    let embedded = info.tile_groups.len() == 1
        && info.tile_groups[0].obu_range.start >= header_range.start
        && info.tile_groups[0].obu_range.end <= header_range.end;
    if !embedded {
        for group in &info.tile_groups {
            total = total.checked_add(au.get(group.obu_range.clone())?.len())?;
        }
    }
    Some(total)
}

/// Validates every fallible precondition of [`pack_av1_bitstream`] (AU ranges, tile raster
/// ordering, offset/size bounds, and staging-buffer capacity) without mutating any session state
/// or copying bitstream bytes, so malformed pictures fail before `retained_dst[setup_dpb]` is
/// released.
pub(super) fn validate_av1_bitstream_pack(
    au: &[u8],
    info: &Av1PictureInfo,
    bitstream_capacity: usize,
) -> Result<()> {
    let header_range = info.frame.header_obu_range.clone();
    let header_bytes = au
        .get(header_range.clone())
        .ok_or(VkAv1DecodeError::Overflow)?;
    let mut out_len = header_bytes.len();
    if out_len > bitstream_capacity {
        return Err(VkAv1DecodeError::Overflow);
    }
    let embedded = info.tile_groups.len() == 1
        && info.tile_groups[0].obu_range.start >= header_range.start
        && info.tile_groups[0].obu_range.end <= header_range.end;
    let mut expect_index: u32 = 0;
    for group in &info.tile_groups {
        let (packed_base, au_base) = if embedded {
            (0usize, header_range.start)
        } else {
            let base = out_len;
            let group_bytes = au
                .get(group.obu_range.clone())
                .ok_or(VkAv1DecodeError::Overflow)?;
            out_len = out_len
                .checked_add(group_bytes.len())
                .ok_or(VkAv1DecodeError::Overflow)?;
            if out_len > bitstream_capacity {
                return Err(VkAv1DecodeError::Overflow);
            }
            (base, group.obu_range.start)
        };
        for tile in &group.tiles {
            if tile.tile_index != expect_index {
                return bad("AV1 tile groups are not in raster order \
                     (tile_offsets would not address tiles sequentially)");
            }
            expect_index += 1;
            let within = tile
                .range
                .start
                .checked_sub(au_base)
                .ok_or(VkAv1DecodeError::Overflow)?;
            let offset = packed_base
                .checked_add(within)
                .ok_or(VkAv1DecodeError::Overflow)?;
            let _ = u32::try_from(offset).map_err(|_| VkAv1DecodeError::Overflow)?;
            let size = tile
                .range
                .end
                .checked_sub(tile.range.start)
                .ok_or(VkAv1DecodeError::Overflow)?;
            let _ = u32::try_from(size).map_err(|_| VkAv1DecodeError::Overflow)?;
        }
    }
    Ok(())
}

fn pack_av1_bitstream(
    au: &[u8],
    info: &Av1PictureInfo,
    out: &mut impl BitstreamSink,
) -> Result<PackedAv1> {
    let header_range = info.frame.header_obu_range.clone();
    let header_bytes = au
        .get(header_range.clone())
        .ok_or(VkAv1DecodeError::Overflow)?;
    let frame_header_offset =
        u32::try_from(out.byte_len()).map_err(|_| VkAv1DecodeError::Overflow)?;
    out.append(header_bytes).ok_or(VkAv1DecodeError::Overflow)?;
    // Frame-OBU form: the single tile group's range sits inside the header
    // OBU, so nothing more is packed â€” tile offsets address the OBU itself.
    let embedded = info.tile_groups.len() == 1
        && info.tile_groups[0].obu_range.start >= header_range.start
        && info.tile_groups[0].obu_range.end <= header_range.end;
    let tile_count: usize = info.tile_groups.iter().map(|group| group.tiles.len()).sum();
    let mut tile_offsets = Vec::with_capacity(tile_count);
    let mut tile_sizes = Vec::with_capacity(tile_count);
    let mut expect_index: u32 = 0;
    for group in &info.tile_groups {
        // Where this group's bytes sit in the packed buffer and in the AU:
        // for the embedded frame-OBU form the group is inside the already
        // packed header OBU; otherwise the group OBU is appended whole here.
        let (packed_base, au_base) = if embedded {
            (frame_header_offset as usize, header_range.start)
        } else {
            let base = out.byte_len();
            out.append(
                au.get(group.obu_range.clone())
                    .ok_or(VkAv1DecodeError::Overflow)?,
            )
            .ok_or(VkAv1DecodeError::Overflow)?;
            (base, group.obu_range.start)
        };
        for tile in &group.tiles {
            if tile.tile_index != expect_index {
                return bad("AV1 tile groups are not in raster order \
                     (tile_offsets would not address tiles sequentially)");
            }
            expect_index += 1;
            let within = tile
                .range
                .start
                .checked_sub(au_base)
                .ok_or(VkAv1DecodeError::Overflow)?;
            let offset =
                u32::try_from(packed_base + within).map_err(|_| VkAv1DecodeError::Overflow)?;
            tile_offsets.push(offset);
            tile_sizes.push(
                u32::try_from(tile.range.end - tile.range.start)
                    .map_err(|_| VkAv1DecodeError::Overflow)?,
            );
        }
    }
    Ok(PackedAv1 {
        tile_offsets,
        tile_sizes,
        frame_header_offset,
    })
}

/// One AV1 reference slot's tracked state (the session-side mirror of the
/// parser's slot order hints, plus what `StdVideoDecodeAV1ReferenceInfo`
/// needs for the slot).
#[derive(Clone, Copy, Debug)]
struct Av1SlotEntry {
    dpb: usize,
    order_hint: u32,
    frame_type: u8,
    saved_order_hints: [u8; 8],
    disable_frame_end_update_cdf: bool,
    segmentation_enabled: bool,
    /// This picture's own `ref_frame_sign_bias` mask (bit per reference name),
    /// stored at refresh: a later reference info for this slot reads its bit,
    /// never the later current frame's bias (FFmpeg stores the same per-picture
    /// `ref_frame_sign_bias_mask`).
    ref_frame_sign_bias_mask: u8,
}

/// The AV1 reference-slot mirror: AV1 slots 0..8 (several may name the same
/// DPB image after a keyframe-style refresh) onto the session's DPB pool.
/// Pure data; `resolve`/`allocate` never mutate, `apply_refresh` is the only
/// write and runs after a successful submit.
#[derive(Clone, Debug)]
pub struct Av1SlotMirror {
    slots: [Option<Av1SlotEntry>; 8],
    capacity: usize,
}

impl Av1SlotMirror {
    /// A mirror over a DPB pool of `capacity` images (clamped to at least one).
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: [None; 8],
            capacity: capacity.max(1),
        }
    }

    /// Pool size this mirror allocates from.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The DPB image AV1 slot `slot` currently names, if refreshed.
    pub fn dpb_of(&self, slot: usize) -> Option<usize> {
        self.slots
            .get(slot)
            .and_then(|entry| entry.as_ref())
            .map(|entry| entry.dpb)
    }

    /// Whether any refreshed AV1 slot currently names DPB image `dpb`.
    /// A retained DST lease for `dpb` is only reachable (by a
    /// show-existing resolve) while this holds. Read-only.
    pub fn names_dpb(&self, dpb: usize) -> bool {
        self.slots
            .iter()
            .any(|entry| entry.as_ref().is_some_and(|held| held.dpb == dpb))
    }

    /// The tracked order hint of AV1 slot `slot`, if refreshed.
    pub fn order_hint_of(&self, slot: usize) -> Option<u32> {
        self.slots
            .get(slot)
            .and_then(|entry| entry.as_ref())
            .map(|entry| entry.order_hint)
    }

    /// `reference_name_slot_indices` for `frame`: reference name 0..7
    /// (LAST..ALTREF) â†’ DPB image, or -1 when that name's AV1 slot was never
    /// refreshed. Read-only.
    /// The DPB image a `show_existing_frame` picture presents again: the
    /// image behind AV1 slot `frame.frame_to_show_map_idx`. Read-only --
    /// resolving a show-existing picture never mutates the mirror, so the
    /// referenced slot keeps naming the same image for later references.
    /// `MissingReference` when that slot was never refreshed (or names no
    /// slot at all): the caller refuses visibly instead of presenting an
    /// empty or stale image. Shared with the D3D12VA session, which copies
    /// the same slot into its transient output.
    pub fn resolve_show_existing(&self, frame: &Av1FrameInfo) -> Result<usize> {
        self.dpb_of(frame.frame_to_show_map_idx as usize)
            .ok_or(VkAv1DecodeError::MissingReference)
    }

    pub fn resolve_ref_names(&self, frame: &Av1FrameInfo) -> [i32; 7] {
        if matches!(
            frame.frame_type,
            Av1FrameType::KeyFrame | Av1FrameType::IntraOnlyFrame
        ) {
            return [-1; 7];
        }
        std::array::from_fn(|name| {
            self.dpb_of(frame.ref_frame_indices[name] as usize)
                .map_or(-1, |dpb| dpb as i32)
        })
    }

    /// Distinct DPB images the frame's reference names resolve to, in name
    /// order (the `reference_slots` a submit chains reference infos onto).
    pub fn reference_dpbs(&self, frame: &Av1FrameInfo) -> Vec<usize> {
        let mut dpbs: Vec<usize> = Vec::new();
        for dpb in self.resolve_ref_names(frame) {
            if dpb >= 0 && !dpbs.contains(&(dpb as usize)) {
                dpbs.push(dpb as usize);
            }
        }
        dpbs
    }

    /// The DPB image the current picture should be set up into: the lowest
    /// image that is neither a current reference nor held by a non-refreshed
    /// slot (an image only refreshed slots name is reused). A picture that
    /// refreshes nothing still needs a reconstructed picture image â€” every
    /// decode operation requires `pSetupReferenceSlot` and drivers may use it
    /// as temporary storage â€” so it takes any image no AV1 slot names (the
    /// session reserves one more image than there are slots, so one always
    /// exists). `Err(DpbExhausted)` when every image is still a live
    /// reference. Read-only.
    pub fn allocate(&self, frame: &Av1FrameInfo, refs: &[usize]) -> Result<usize> {
        let holders = |dpb: usize| -> Vec<usize> {
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(slot, entry)| {
                    entry
                        .as_ref()
                        .is_some_and(|held| held.dpb == dpb)
                        .then_some(slot)
                })
                .collect()
        };
        if frame.refresh_frame_flags == 0 {
            return (0..self.capacity)
                .find(|&dpb| holders(dpb).is_empty())
                .ok_or(VkAv1DecodeError::DpbExhausted);
        }
        let refresh = frame.refresh_frame_flags;
        let free = (0..self.capacity).find(|&dpb| !refs.contains(&dpb) && holders(dpb).is_empty());
        let refreshed_only = (0..self.capacity).find(|&dpb| {
            !refs.contains(&dpb)
                && !holders(dpb).is_empty()
                && holders(dpb).iter().all(|&slot| (refresh >> slot) & 1 == 1)
        });
        free.or(refreshed_only)
            .ok_or(VkAv1DecodeError::DpbExhausted)
    }

    /// Applies `frame`'s refresh to the mirror with the picture now living in
    /// DPB image `dpb`: every refreshed slot names it with the frame's order
    /// hint, type, saved (pre-refresh) order hints and reference flags.
    pub fn apply_refresh(&mut self, frame: &Av1FrameInfo, dpb: usize) {
        let saved = order_hints_u8(frame);
        let mask = sign_bias_mask(frame);
        for slot in 0..8 {
            if (frame.refresh_frame_flags >> slot) & 1 == 1 {
                self.slots[slot] = Some(Av1SlotEntry {
                    dpb,
                    order_hint: frame.order_hint,
                    frame_type: frame_type_raw(frame.frame_type),
                    saved_order_hints: saved,
                    disable_frame_end_update_cdf: frame.disable_frame_end_update_cdf,
                    segmentation_enabled: frame.segmentation.segmentation_enabled,
                    ref_frame_sign_bias_mask: mask,
                });
            }
        }
    }

    /// When `show_existing_frame` presents a stored keyframe, AV1 refreshes
    /// every reference slot with that keyframe (mirroring `av1.rs:576-584`).
    pub fn apply_show_existing_keyframe(&mut self, slot_idx: usize) -> bool {
        let Some(entry) = self.entry(slot_idx).copied() else {
            return false;
        };
        if entry.frame_type != frame_type_raw(Av1FrameType::KeyFrame) {
            return false;
        }
        self.slots.fill(Some(entry));
        true
    }

    /// The tracked entry behind AV1 slot `slot` (reference-info building).
    fn entry(&self, slot: usize) -> Option<&Av1SlotEntry> {
        self.slots.get(slot).and_then(|entry| entry.as_ref())
    }
}

/// The single allocation authority for one coded picture's submit: the
/// reference-name mapping, the distinct reference DPB images, and the setup
/// DPB image the decode reconstructs into. `Session::decode_picture` builds
/// its `pSetupReferenceSlot` (and the inactive begin-coding binding) from
/// `setup_dpb` and applies the mirror refresh with the index read back from
/// that submitted slot; the pure fixture simulation drives this same planner.
/// The mirror's slot->DPB assignment and the image the GPU writes therefore
/// cannot diverge by construction — the show-existing probe asserts the
/// session's recorded submitted index equals this plan on the laptop.
/// Read-only on the mirror.
#[derive(Clone, Debug)]
struct Av1SetupPlan {
    ref_names: [i32; 7],
    ref_dpbs: Vec<usize>,
    setup_dpb: usize,
}

fn plan_av1_setup(mirror: &Av1SlotMirror, frame: &Av1FrameInfo) -> Result<Av1SetupPlan> {
    let ref_names = mirror.resolve_ref_names(frame);
    // An inter/switch frame referencing an unpopulated slot cannot be decoded validly;
    // surface `MissingReference` before allocation/submit so the pipeline can recover via IDR.
    if !matches!(
        frame.frame_type,
        Av1FrameType::KeyFrame | Av1FrameType::IntraOnlyFrame
    ) && ref_names.contains(&-1)
    {
        return Err(VkAv1DecodeError::MissingReference);
    }
    let ref_dpbs = mirror.reference_dpbs(frame);
    let setup_dpb = mirror.allocate(frame, &ref_dpbs)?;
    Ok(Av1SetupPlan {
        ref_names,
        ref_dpbs,
        setup_dpb,
    })
}

/// A live native AV1 Vulkan Video decode session: the probe's chosen
/// device/queue, the video session + parameters, the DPB/output image pools,
/// one bitstream staging buffer and one timeline semaphore signalled per
/// picture. Mirrors the H.264/HEVC sessions' shape and contracts (distinct
/// output only, leased images never reused while outstanding). Not
/// thread-safe; in-order submits.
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
    /// Kept for shape parity with the H.264 session (whose verify copy
    /// submits here); the AV1 verify copy submits on the decode queue.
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
    /// verify copy): fence-waited in place, never decodes.
    commands: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_commands: vk::CommandBuffer,
    /// The auxiliary path's fence (see `commands`), plus whether a submit on it is in flight.
    fence: vk::Fence,
    fence_in_flight: AtomicBool,
    pending_staging: Vec<vk_common::PendingStaging>,
    /// The fully-async decode ring (see the H.264 session's).
    ring: Vec<DecodeRingSlot>,
    /// In-flight accounting for `ring` (see `vk_decode::RingTracker`).
    tracker: RingTracker,
    /// Reusable per-picture submit scratch, sized at open.
    submit_scratch: SubmitScratch<
        StdVideoDecodeAV1ReferenceInfo,
        vk::VideoDecodeAV1DpbSlotInfoKHR<'static>,
    >,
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
    /// Whether each pool was created with its transfer usage (the probed
    /// format features carried it): the DPB pool's `TRANSFER_SRC` keeps the
    /// ignored probe's DPB-direct staging reads possible, and the output
    /// pool's `TRANSFER_DST` is granted symmetrically. Production
    /// show-existing never copies out of the DPB (see `retained_dst`), so
    /// these no longer gate any presentation route; the session-open log
    /// prints them with the picked format features.
    dpb_transfer_src: bool,
    output_transfer_dst: bool,
    coded: vk::Extent2D,
    display: (u32, u32),
    /// The `maxActiveReferencePictures` this session was created with: a
    /// picture naming more distinct active references is refused before submit.
    active_reference_pictures: u32,
    slot_mirror: Av1SlotMirror,
    /// Retained DST leases by DPB index: `retained_dst[dpb]` is this
    /// session's own `Arc<OutputLease>` clone for the last picture that
    /// refreshed a slot naming `dpb`, so that picture's DST output slot
    /// stays out of the output pool (its `Drop` returns the slot only at
    /// the last `Arc`) until the session releases it. This is the
    /// FFmpeg shape: `av1dec.c`'s show-existing path re-emits the
    /// referenced frame's DST `AVFrame` (refcounted), never a DPB copy.
    /// A coded picture stores its clone only when it refreshes a slot
    /// (`refresh_frame_flags != 0` — a transient picture is never a
    /// show-existing target). The clone for a DPB index is released
    /// before that index is reallocated as a setup slot, and a sweep
    /// after every refresh releases indices no slot names any more
    /// (`retained_dpbs_to_release`); release drops only the session's
    /// clone, so a presenter-held lease keeps the image alive and
    /// un-reused regardless. `show_existing_frame` re-leases the retained
    /// clone: same image, format and already-signalled timeline value,
    /// so the presenter's DST-layout sampling and `copy_plane0_to_host`
    /// readback work unchanged in layered and separate DPB modes alike.
    /// Indexed by DPB image (`0..slot_mirror.capacity()`), `None` until a
    /// picture refreshing that index has decoded.
    retained_dst: Vec<Option<Arc<OutputLease>>>,
    /// The setup DPB index of the most recent coded submit, read back from the
    /// submitted `pSetupReferenceSlot.slotIndex` — the exact index the mirror
    /// refresh was applied with — plus that setup image and the output-pool
    /// image taken for the picture (`output_pool.take()`'s result). Recorded
    /// for the ignored show-existing probe's allocation trace; `None`/null
    /// until the first coded submit.
    last_setup_dpb: Option<usize>,
    last_setup_image: vk::Image,
    last_output_image: vk::Image,
    /// Kept alive for the session: the sequence header inside the video
    /// session points here.
    #[allow(dead_code)]
    std_params: Box<OwnedStdAv1Params>,
    /// The sequence this session was opened for (change = new session).
    seq_params: Av1SeqParams,
    /// The open-time bitstream buffer, moved into ring slot 0 at open (null
    /// handles afterwards; `Drop` skips nulls).
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
    bitstream_capacity: usize,
    min_bitstream_size_alignment: u64,
}

/// Releases `retained_dst[setup_dpb]` before `output_pool.take()` when this session holds
/// the only `Arc<OutputLease>` reference, so overwriting a DPB target immediately frees its
/// prior DST slot instead of spuriously failing with `PipelineFull`; clears any remaining
/// session-side retain only after a slot is taken.
fn take_output_with_retained_release(
    output_pool: &FreeList<Arc<PictureSlot>>,
    retained_dst: &mut [Option<Arc<OutputLease>>],
    setup_dpb: usize,
) -> Option<Arc<PictureSlot>> {
    if let Some(retained) = retained_dst.get_mut(setup_dpb)
        && retained
            .as_ref()
            .is_some_and(|lease| Arc::strong_count(lease) == 1)
    {
        *retained = None;
    }
    let output_slot = output_pool.take()?;
    if let Some(retained) = retained_dst.get_mut(setup_dpb) {
        *retained = None;
    }
    Some(output_slot)
}

// SAFETY: a session is owned outright by one decoder at a time and moved only
// by ownership (never shared); its methods take `&mut self` for every submit,
// and the raw staging pointer is touched only by that owner. Moving it
// between threads therefore cannot race itself.
unsafe impl Send for Session {}

impl Session {
    /// Probes the loader's devices for AV1 Vulkan Video decode of `params`
    /// and opens a session on the first device that offers it (see
    /// `vk_decode::Session::open`).
    pub fn open(params: &Av1SeqParams, bitstream_capacity: usize) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Owned)
    }

    /// Opens a session on the caller's shared device (see
    /// `vk_decode::Session::open_on_device`): the presenter on that device
    /// samples the leased output images in place.
    pub fn open_on_device(
        params: &Av1SeqParams,
        bitstream_capacity: usize,
        shared: SharedDevice,
    ) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Shared(shared))
    }

    fn open_inner(
        params: &Av1SeqParams,
        bitstream_capacity: usize,
        source: OpenSource,
    ) -> Result<Self> {
        let (coded, needed_dpb) = open_params(params)?;
        // Validate the AV1 video profile before any Owned instance/validation allocation.
        let _ = video_profile_av1(params)?;
        // SAFETY: plain Vulkan calls on handles made here (an owned open) or
        // lent by the caller (a shared open, whose instance/device this
        // function never destroys); the returned Session's Drop frees
        // everything it created, in creation order.
        unsafe {
            let OpenedSource {
                owned,
                entry,
                instance,
                physical_devices,
                shared_device,
                video_family_hint,
                copy_family_hint,
                queue_lock,
                instance_fns,
                validation,
            } = vk_common::open_vulkan_source(source)?;
            let mut owned_guard = OwnedOpenGuard::new(owned, &instance, validation);
            // The probe: extensions, then an AV1 decode queue family, then caps.
            let (profile, mut usage_info, mut av1_profile) = video_profile_av1(params)?;
            let profile = profile
                .push_next(&mut usage_info)
                .push_next(&mut av1_profile);
            let mut chosen: Option<(
                vk::PhysicalDevice,
                Probe,
                vk::VideoFormatPropertiesKHR<'static>,
                vk::VideoFormatPropertiesKHR<'static>,
                OutputMode,
                u32,
            )> = None;
            let mut first_refusal: Option<String> = None;
            for physical in physical_devices {
                let probed = match probe_device_general(
                    &instance,
                    &instance_fns,
                    physical,
                    &profile,
                    vk::VideoCodecOperationFlagsKHR::DECODE_AV1,
                    c"VK_KHR_video_decode_av1",
                    &coded,
                    video_family_hint,
                ) {
                    Ok(Some(found)) => found,
                    Ok(None) => continue,
                    Err(e) => {
                        eprintln!("nightjar vk_decode_av1 probe: {e}");
                        if first_refusal.is_none() {
                            first_refusal = Some(e.to_string());
                        }
                        continue;
                    }
                };
                let (family, probe) = probed;
                eprintln!("nightjar vk_decode_av1 probe: {}", probe.describe());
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
                            "nightjar vk_decode_av1 probe: no picture format for {} on {:?}",
                            probe.describe(),
                            probe.device_name
                        );
                        continue;
                    }
                    Err(e) => {
                        eprintln!("nightjar vk_decode_av1 probe: format query failed: {e}");
                        if first_refusal.is_none() {
                            first_refusal = Some(e.to_string());
                        }
                        continue;
                    }
                };
                let (dpb_props, output_props, mode) = found;
                chosen = Some((physical, probe, dpb_props, output_props, mode, family));
                break;
            }
            let (physical, probe, dpb_props, output_props, mode, queue_family) = chosen
                .ok_or_else(|| match first_refusal {
                    Some(why) => VkAv1DecodeError::Unsupported(why),
                    None => VkAv1DecodeError::Unsupported(
                        "no Vulkan device offers VK_KHR_video_decode_queue + \
                         VK_KHR_video_decode_av1 with an AV1 decode queue family \
                         (see the probe lines above for each device's caps)"
                            .into(),
                    ),
                })?;
            if let Some(wanted) = video_family_hint
                && wanted != queue_family
            {
                return unsupported(format!(
                    "the shared device's video queue family {wanted} does not decode AV1 \
                     (the probe found family {queue_family} on {:?})",
                    probe.device_name
                ));
            }
            // Distinct output only, exactly as the H.264/HEVC sessions:
            // coincident DPB output cannot be leased without overwriting a
            // shown picture.
            if mode == OutputMode::Coincide {
                eprintln!(
                    "nightjar vk_decode_av1 probe: {} offers only DPB-and-output coincide, \
                     which leased output cannot use (see the probe line above)",
                    probe.device_name
                );
                return unsupported(
                    "the device offers only DPB-and-output coincide; leased presentation \
                     needs distinct output images",
                );
            }
            // Round the coded extent up to this device's picture-access
            // granularity (verified within its coded-extent range): every
            // picture image and every picture resource use the rounded extent
            // from here on (`Session::coded`), while the session itself is
            // created at the caps maxima below; the render crop is unchanged
            // (see `vk_decode::Session::open_inner`).
            let coded =
                av1_session_extent(coded, probe.min_coded, probe.max_coded, probe.granularity)
                    .ok_or_else(|| {
                        VkAv1DecodeError::Unsupported(format!(
                            "the device cannot take the AV1 sequence maximum extent \
                     {}x{} at its picture-access granularity {}x{} within its \
                     probed range {}x{}..{}x{}; caps were: {}",
                            coded.width,
                            coded.height,
                            probe.granularity.width,
                            probe.granularity.height,
                            probe.min_coded.width,
                            probe.min_coded.height,
                            probe.max_coded.width,
                            probe.max_coded.height,
                            probe.describe()
                        ))
                    })?;
            // Refuse visibly when the clamped active-reference count would
            // fall below what AV1 needs (see `av1_active_limit`), instead of
            // silently creating a session a multi-reference picture cannot use.
            let _active_limit = av1_active_limit(
                probe.max_active_reference_pictures,
                probe.max_dpb_slots,
                needed_dpb,
            )?;
            let copy_family = copy_family_hint
                .unwrap_or_else(|| copy_queue_family(&instance, physical, queue_family));
            let OpenedVideoDevice {
                device,
                video_queue,
                decode_queue,
                queue,
                copy_queue,
            } = vk_common::open_video_device(
                &instance,
                physical,
                shared_device,
                &EXTENSIONS_AV1,
                queue_family,
                copy_family,
                &probe,
            )?;
            if owned {
                owned_guard.arm_device(device.clone());
            }
            let mem_props = instance.get_physical_device_memory_properties(physical);
            // Format features of the picked formats: refuse visibly when they
            // lack the decode features the distinct DPB/output images require.
            let dpb_features = format_optimal_features(&instance, physical, dpb_props.format);
            let output_features = format_optimal_features(&instance, physical, output_props.format);
            if format_features_refused(dpb_features, output_features) {
                return unsupported(format!(
                    "picked picture formats lack the required optimal-tiling decode features \
                     (dpb 0x{:x} must carry VIDEO_DECODE_DPB, output 0x{:x} \
                     must carry VIDEO_DECODE_OUTPUT); caps were: {}",
                    dpb_features.as_raw(),
                    output_features.as_raw(),
                    probe.describe()
                ));
            }
            eprintln!(
                "nightjar vk_decode_av1 probe: picked formatFeatures \
                 dpb_format={} dpb_features=0x{:x} dpb_sampled={} dpb_transfer_src={} \
                 dpb_video_decode_dpb={} dpb_video_decode_output={} \
                 output_format={} output_features=0x{:x} output_sampled={} \
                 output_transfer_src={} output_transfer_dst={} output_storage={} \
                 output_video_decode_output={}",
                dpb_props.format.as_raw(),
                dpb_features.as_raw(),
                dpb_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                dpb_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
                dpb_features.contains(vk::FormatFeatureFlags::VIDEO_DECODE_DPB_KHR),
                dpb_features.contains(vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR),
                output_props.format.as_raw(),
                output_features.as_raw(),
                output_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                output_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
                output_features.contains(vk::FormatFeatureFlags::TRANSFER_DST),
                output_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
                output_features.contains(vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR),
            );
            let std_params = OwnedStdAv1Params::build(params)?;
            // AV1 signals no max DPB: the need is the fixed 8 reference slots
            // (module header) plus one transient image for pictures that refresh
            // nothing but still need a reconstructed-picture DPB image, clamped to
            // what the device offers. Cap at MAX_DPB_SLOTS (60, see vk_decode):
            // outputs are slots + 2 = 62 at most, below the presenter's 64-image
            // wrap cache.
            let slots = (needed_dpb + 1).clamp(1, dpb_slot_cap(probe.max_dpb_slots));
            // The profile chain also goes into every picture image's
            // `VkVideoProfileListInfoKHR` (VUID-VkImageCreateInfo-usage-04815).
            let (profile, mut usage_info, mut av1_profile) = video_profile_av1(params)?;
            let profile = profile
                .push_next(&mut usage_info)
                .push_next(&mut av1_profile);
            let video_session = vk_common::create_video_session(
                &device,
                &video_queue,
                queue_family,
                &profile,
                output_props.format,
                dpb_props.format,
                &probe,
            )?;
            let session_parameters = {
                let mut av1_params = vk::VideoDecodeAV1SessionParametersCreateInfoKHR::default()
                    .std_sequence_header(&std_params.seq);
                let create = vk::VideoSessionParametersCreateInfoKHR::default()
                    .video_session(video_session)
                    .push_next(&mut av1_params);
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
                    return Err(VkAv1DecodeError::Vulkan(result));
                }
                parameters
            };
            let session_memory = vk_common::allocate_and_bind_session_memory(
                &device,
                &video_queue,
                video_session,
                session_parameters,
                &mem_props,
                "nightjar vk_decode_av1",
            )?;
            let mut open_guard = SessionOpenGuard::new(
                &device,
                &video_queue,
                &instance,
                owned_guard.disarm(),
                owned,
                video_session,
                session_parameters,
                session_memory,
            );
            let bitstream_capacity = vk_common::create_session_queue_objects(
                &device,
                queue_family,
                copy_family,
                &mem_props,
                &profile,
                bitstream_capacity,
                probe.min_bitstream_size_alignment,
                &mut open_guard,
            )?;
            // Every queue object exists: transfer ownership to the Session
            // (whose Drop and guards own teardown from here). The disarmed
            // guard's own drop destroys nothing.
            let SessionOpenParts {
                validation,
                session_memory,
                semaphore,
                pool,
                commands,
                copy_pool,
                copy_commands,
                fence,
                bitstream_buffer,
                bitstream_memory,
                bitstream_mapped,
            } = open_guard.disarm();
            // Ownership transfer (see `vk_decode::Session::open_inner`): the loader
            // entry moves into the device guard for an owned session; a shared
            // session's guard destroys nothing. Output slots share the semaphore guard.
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
            let semaphore_guard =
                Arc::new(SemaphoreGuard::new(semaphore, Arc::clone(&device_guard)));
            // Grant each pool its transfer usage only when the probed
            // optimal-tiling features carry it, so pool creation never
            // regresses on a driver lacking them: the DPB pool's
            // TRANSFER_SRC keeps the ignored probe's DPB-direct staging
            // reads possible (production show-existing re-leases retained
            // DST images and never copies out of the DPB), and the output
            // pool's TRANSFER_DST is granted symmetrically.
            let dpb_transfer_src = dpb_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC);
            let output_transfer_dst =
                output_features.contains(vk::FormatFeatureFlags::TRANSFER_DST);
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
                pending_staging: Vec::new(),
                ring: Vec::new(),
                tracker: RingTracker::new(),
                submit_scratch: SubmitScratch::new(
                    (probe.max_active_reference_pictures as usize).max(1) + 2,
                ),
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
                // DPB images take the output pool's create-flag shape —
                // probed flags minus DISJOINT, plus
                // MUTABLE_FORMAT/EXTENDED_USAGE — so their single-bind
                // packed layout matches the output images' layout that
                // transfer copies read back correctly (see
                // `dpb_create_flags_for`; FFmpeg likewise never creates
                // its DPB pool disjoint).
                dpb_create_flags: dpb_create_flags_for(dpb_props.image_create_flags),
                output_create_flags: output_props.image_create_flags
                    | vk::ImageCreateFlags::MUTABLE_FORMAT
                    | vk::ImageCreateFlags::EXTENDED_USAGE,
                // Distinct DPB images are dedicated reference/setup slots
                // (`VIDEO_DECODE_DPB_KHR`, matching the DPB-only format probe
                // and FFmpeg `libavcodec/vulkan_decode.c:1406-1407`).
                dpb_usage_flags: match mode {
                    OutputMode::Distinct => {
                        let mut usage = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR;
                        if dpb_transfer_src {
                            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
                        }
                        usage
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
                output_usage_flags: {
                    let mut usage = output_usage_with_storage(
                        output_props.image_usage_flags
                            & (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::SAMPLED),
                        output_features,
                    );
                    if output_transfer_dst {
                        usage |= vk::ImageUsageFlags::TRANSFER_DST;
                    }
                    usage
                },
                dpb_transfer_src,
                output_transfer_dst,
                coded,
                // No render size is known until the first frame; the
                // sequence maximum stands in and `decode_picture` updates it.
                display: (params.max_frame_width, params.max_frame_height),
                active_reference_pictures: probe.max_active_reference_pictures,
                // Capacity is the session slot count, so mirror slots and
                // image-pool slots always agree.
                slot_mirror: Av1SlotMirror::new(slots as usize),
                // One retained-DST slot per DPB image (see `retained_dst`):
                // empty until a picture refreshing that index decodes.
                retained_dst: vec![None; slots as usize],
                last_setup_dpb: None,
                last_setup_image: vk::Image::default(),
                last_output_image: vk::Image::default(),
                std_params,
                seq_params: params.clone(),
                bitstream_buffer,
                bitstream_memory,
                bitstream_mapped,
                bitstream_capacity,
                min_bitstream_size_alignment: probe.min_bitstream_size_alignment.max(1),
            };
            // The async decode ring before the first-use reset (see the
            // H.264 session's open).
            session.open_decode_ring(&mem_props, &profile)?;
            // First-use reset on the decode queue before any decode (FFmpeg
            // `decode_reset`; see `vk_decode::Session::open_inner`).
            session.reset_video_session()?;
            session.make_picture_pools(slots, &mem_props, &probe, &profile)?;
            Ok(session)
        }
    }

    fn submit_ctx(&self) -> QueueSubmitCtx<'_> {
        QueueSubmitCtx {
            device: &self.device,
            queue_lock: self.queue_lock,
            fence: self.fence,
            fence_in_flight: &self.fence_in_flight,
        }
    }

    /// Allocates the DPB image pool (and the distinct output pool), transitions
    /// DPB images to `VIDEO_DECODE_DPB_KHR` and distinct output images to
    /// `VIDEO_DECODE_DST_KHR`, and logs the mode taken.
    fn make_picture_pools(
        &mut self,
        slots: u32,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        probe: &Probe,
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<()> {
        let extra_log = format!(
            " dpb_create_flags={:#x} output_create_flags={:#x} \
             dpb_transfer_src={} output_transfer_dst={}",
            self.dpb_create_flags.as_raw(),
            self.output_create_flags.as_raw(),
            self.dpb_transfer_src,
            self.output_transfer_dst,
        );
        // SAFETY: all handles belong to this session's live device. Pools are
        // installed onto `self` before the layout-transition submit so a wait
        // timeout retains them until `Drop` quiescence confirms completion.
        let pools = unsafe {
            self.submit_ctx().allocate_picture_pools(
                &PicturePoolParams {
                    instance: &self.instance,
                    physical_device: self.physical_device,
                    device_guard: &self.device_guard,
                    semaphore_guard: &self.semaphore_guard,
                    queue_family: self.queue_family,
                    copy_family: self.copy_family,
                    mode: self.mode,
                    layered_dpb: self.layered_dpb,
                    layered_array_layers: self.layered_array_layers,
                    format: self.format,
                    output_format: self.output_format,
                    dpb_create_flags: self.dpb_create_flags,
                    output_create_flags: self.output_create_flags,
                    dpb_usage_flags: self.dpb_usage_flags,
                    output_usage_flags: self.output_usage_flags,
                    dpb_component_mapping: self.dpb_component_mapping,
                    output_component_mapping: self.output_component_mapping,
                    coded: self.coded,
                    slots,
                    log_prefix: "nightjar vk_decode_av1",
                    extra_log: &extra_log,
                },
                mem_props,
                probe,
                profile,
            )?
        };
        self.dpb_images = pools.dpb_images;
        if let Some(output_pool) = pools.output_pool {
            self.output_pool = output_pool;
        }
        // SAFETY: `self` now owns both pools and `self.commands` is idle.
        unsafe {
            self.submit_ctx().transition_picture_pools(
                self.queue,
                self.commands,
                pools.layered,
                &self.dpb_images,
                &pools.output_handles,
            )?;
        }
        Ok(())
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

    /// The logical device this session decodes on (its own, or the shared
    /// lender's).
    pub fn device_handle(&self) -> vk::Device {
        self.device.handle()
    }

    /// The decode queue family submits run on.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The whole-picture format DPB (and, in `Distinct` mode, output) images
    /// carry.
    pub fn picture_format(&self) -> vk::Format {
        self.format
    }

    /// Whether this session's DPB pool is the single layered image (tests).
    #[cfg(test)]
    fn is_layered(&self) -> bool {
        vk_common::is_layered(self.layered_dpb, self.mode)
    }

    /// The `(image, layer_count)` a DPB slot's barrier covers (tests).
    #[cfg(test)]
    fn dpb_image_and_layers(&self, slot: usize) -> (vk::Image, u32) {
        vk_common::dpb_image_and_layers(&self.dpb_images, self.is_layered(), slot)
    }

    /// `(view, baseArrayLayer)` for DPB `slot` (used by the ignored probe tests).
    #[cfg(test)]
    fn dpb_view_and_layer(&self, slot: usize) -> (vk::ImageView, u32) {
        vk_common::dpb_view_and_layer(&self.dpb_images, self.is_layered(), slot)
    }

    /// Decodes one access unit (`au` + its Phase-1 `info`) and acknowledges
    /// its submit on the async decode ring without waiting for the GPU (the
    /// lease's timeline value is the presenter's wait). Every refusing
    /// derivation (std structs, packing, submittability) is built before the
    /// slot mirror mutates, and the output image is reserved before the
    /// refresh is applied, so `PipelineFull` leaves no trace; the mirror
    /// updates immediately after a successful submit record — the decode
    /// queue's in-order semantics make that the same ordering the old
    /// post-wait refresh observed.
    pub fn decode_picture(&mut self, au: &[u8], info: &Av1PictureInfo) -> Result<DecodedPicture> {
        if info.params != self.seq_params {
            return Err(VkAv1DecodeError::ParameterChange(
                "sequence parameter change needs a new video session \
                 (this phase opens one per AV1 sequence)",
            ));
        }
        // Show-existing pictures are never submitted (no tile data, no std
        // show flag): re-present the referenced picture's retained DST
        // output instead (see `decode_show_existing`).
        if info.frame.show_existing_frame {
            return self.decode_show_existing(info);
        }
        check_picture_submittable(info, au.len())?;
        let std_picture = OwnedStdAv1Picture::build(info)?;
        // Validate packed + aligned bitstream size before claiming a ring slot, then pack
        // directly into host-visible staging memory with no intermediate heap allocation.
        let packed_len = av1_packed_len(au, info).ok_or(VkAv1DecodeError::Overflow)?;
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
            None => return Err(VkAv1DecodeError::Overflow),
        };
        // Claim the next ring slot before touching its bitstream buffer (see
        // the H.264 session): poll, and bounded-wait only at ring wrap.
        let ring_slot = self.begin_decode_submit()?;
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        // Validate references and reserve an output slot BEFORE packing the
        // bitstream into staging memory so `PipelineFull` / `MissingReference`
        // returns never waste a memcpy/zero-pad on retry.
        let plan = plan_av1_setup(&self.slot_mirror, &info.frame)?;
        let ref_names = plan.ref_names;
        let ref_dpbs = &plan.ref_dpbs;
        if distinct_refs_over_limit(ref_dpbs.len(), self.active_reference_pictures) {
            return unsupported(format!(
                "picture names {} distinct active references, over this session's {} \
                 maxActiveReferencePictures",
                ref_dpbs.len(),
                self.active_reference_pictures
            ));
        }
        // Validate tile ordering and all packing bounds BEFORE releasing any prior retained output
        // slot, so a malformed picture cannot break the retained-output invariant on a tight DPB.
        validate_av1_bitstream_pack(au, info, self.bitstream_capacity)?;
        let setup_dpb = plan.setup_dpb;
        // If `retained_dst[setup_dpb]` is uniquely held by this session, release it BEFORE
        // `output_pool.take()` so overwriting `setup_dpb` immediately returns its DST slot
        // instead of spuriously hitting `PipelineFull` on tight output pools; a presenter-
        // held clone (`strong_count > 1`) stays untouched until `take()` succeeds.
        let Some(output_slot) =
            take_output_with_retained_release(&self.output_pool, &mut self.retained_dst, setup_dpb)
        else {
            return Err(VkAv1DecodeError::PipelineFull);
        };
        let lease = Arc::new(OutputLease::new(
            Arc::clone(&output_slot),
            self.signalled + 1,
            self.queue_family,
            self.output_format,
            self.generation,
            Arc::clone(&self.output_pool),
        ));
        let packed_pic = {
            // SAFETY: the staging buffer is `self.bitstream_capacity` bytes of host-visible,
            // coherent memory; `begin_decode_submit` above proved no GPU work reads this slot.
            let mut mapped = unsafe {
                MappedSlice::new(
                    self.ring[ring_slot].bitstream_mapped,
                    self.bitstream_capacity,
                )
            };
            let pic = pack_av1_bitstream(au, info, &mut mapped)?;
            mapped.zero_pad(padded);
            pic
        };
        // Reference infos, one per distinct DPB image, in name order, each
        // from the reference picture's tracked entry — including its whole
        // stored sign-bias mask (see `build_reference_info`).
        self.submit_scratch.clear();
        let SubmitScratch {
            std_references,
            dpb_slot_infos,
            resources,
            slots,
            reference_slots,
            begin_reference_slots,
            barrier_images,
            seen,
            image_barriers,
            ..
        } = &mut self.submit_scratch;
        let layered = vk_common::is_layered(self.layered_dpb, self.mode);
        for &dpb in ref_dpbs {
            resources.push(vk_common::dpb_picture_resource(
                &self.dpb_images,
                layered,
                self.coded,
                dpb,
            ));
        }
        for &dpb in ref_dpbs {
            let name = ref_names
                .iter()
                .position(|&mapped| mapped == dpb as i32)
                .expect("reference_dpbs came from resolve_ref_names");
            let av1_slot = info.frame.ref_frame_indices[name] as usize;
            let entry = self
                .slot_mirror
                .entry(av1_slot)
                .expect("a resolved reference slot is tracked");
            std_references.push(build_reference_info(entry));
        }
        for index in 0..ref_dpbs.len() {
            dpb_slot_infos.push(vk::VideoDecodeAV1DpbSlotInfoKHR {
                // SAFETY: all reference infos were pushed above and `index < len`; the vector
                // is not reallocated before submission.
                p_std_reference_info: unsafe { std_references.as_ptr().add(index) },
                ..Default::default()
            });
        }
        for (index, &dpb) in ref_dpbs.iter().enumerate() {
            slots.push(vk::VideoReferenceSlotInfoKHR {
                slot_index: dpb as i32,
                // SAFETY: all picture resources were pushed above and `index < len`; the
                // vector is not reallocated before submission.
                p_picture_resource: unsafe { resources.as_ptr().add(index) },
                ..Default::default()
            });
        }
        for (index, slot) in slots.iter().enumerate() {
            let mut chained = *slot;
            // SAFETY: all DPB slot infos were pushed above and `index < len`; the vector is
            // not reallocated before submission.
            chained.p_next = unsafe { dpb_slot_infos.as_ptr().add(index) }.cast();
            reference_slots.push(chained);
        }
        // `vkCmdDecodeVideoKHR` requires pSetupReferenceSlot whenever
        // `maxDpbSlots > 0`; the setup DPB image above is always allocated (a
        // transient one for pictures that refresh nothing). The slot is activated
        // only if the frame's refresh flags request reference picture setup.
        let setup_resource = vk_common::dpb_picture_resource(
            &self.dpb_images,
            layered,
            self.coded,
            setup_dpb,
        );
        let setup_reference = build_setup_reference_info(&info.frame);
        let setup_dpb_slot_info =
            vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&setup_reference);
        let setup_slot = vk::VideoReferenceSlotInfoKHR {
            slot_index: setup_dpb as i32,
            p_picture_resource: ptr::from_ref(&setup_resource),
            p_next: ptr::from_ref(&setup_dpb_slot_info).cast_mut().cast(),
            ..Default::default()
        };
        // The setup index actually submitted, read back from the slot struct:
        // the mirror refresh below applies with this value (and the probe
        // asserts it against the planner), never a second allocation choice.
        let submitted_setup_dpb = usize::try_from(setup_slot.slot_index)
            .expect("the submitted setup slot index comes from plan_av1_setup (>= 0)");
        debug_assert_eq!(submitted_setup_dpb, setup_dpb);
        // Bind the reconstructed picture's resource in the coding scope as an
        // inactive reference (slotIndex -1) unless already active (see the H.264
        // session); the decode activates the DPB slot inside the scope.
        fill_begin_reference_slots(begin_reference_slots, reference_slots.as_slice(), setup_slot);
        let output_resource = vk_common::picture_resource(self.coded, &output_slot);
        let output_image = lease.image();
        let tile_count =
            u32::try_from(packed_pic.tile_offsets.len()).map_err(|_| VkAv1DecodeError::Overflow)?;
        let mut av1_picture = vk::VideoDecodeAV1PictureInfoKHR::default()
            .std_picture_info(&std_picture.picture)
            .reference_name_slot_indices(ref_names)
            .frame_header_offset(packed_pic.frame_header_offset)
            .tile_offsets(&packed_pic.tile_offsets)
            .tile_sizes(&packed_pic.tile_sizes);
        av1_picture.tile_count = tile_count;
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.ring[ring_slot].bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(padded as u64)
            .reference_slots(reference_slots.as_slice())
            .push_next(&mut av1_picture);
        decode_info.dst_picture_resource = output_resource;
        decode_info.p_setup_reference_slot = ptr::from_ref(&setup_slot);
        // Per-decode barrier images (FFmpeg `libavcodec/vulkan_decode.c:529-627`
        // in master): the setup DPB image, every reference DPB image, and the
        // distinct output image. Duplicates (the layered image, a slot that is
        // both setup and reference) are dropped inside `submit_decode`.
        let (setup_image, setup_layers) =
            vk_common::dpb_image_and_layers(&self.dpb_images, layered, setup_dpb);
        barrier_images.push((setup_image, true, setup_layers));
        for &dpb in ref_dpbs {
            let (image, layers) =
                vk_common::dpb_image_and_layers(&self.dpb_images, layered, dpb);
            barrier_images.push((image, true, layers));
        }
        barrier_images.push((output_slot.image, false, 1));
        Self::submit_decode_parts(
            &self.device,
            self.queue_lock,
            self.fence,
            &self.fence_in_flight,
            &self.ring[ring_slot],
            self.queue,
            &self.video_queue,
            &self.decode_queue,
            self.video_session,
            self.session_parameters,
            self.semaphore,
            self.signalled + 1,
            &decode_info,
            begin_reference_slots.as_slice(),
            barrier_images.as_slice(),
            seen,
            image_barriers,
        )?;
        let value = self.signalled + 1;
        self.signalled = value;
        // Acknowledged, not completed (see the H.264 session): confirmed at a
        // later submit entry by the ring fence.
        self.tracker.record_submit(value, ring_slot);
        // The submit is queued in order behind every prior decode, so the
        // driver will hold the picture in the setup slot before anything
        // that reads this mirror records after it: apply the refresh now (a
        // no-op for a picture that refreshes nothing) with the submitted
        // setup index, record the actual submitted setup/output images for
        // the probe's allocation trace, and learn the render size for
        // readback.
        self.last_setup_dpb = Some(submitted_setup_dpb);
        self.last_setup_image = setup_image;
        self.last_output_image = output_slot.image;
        self.slot_mirror
            .apply_refresh(&info.frame, submitted_setup_dpb);
        // Retain this picture's DST lease under its setup DPB index when
        // it refreshes a slot (see `retained_dst`), then sweep retained
        // indices this refresh left unnamed by every slot: their DST
        // slots return to the output pool instead of starving later
        // decodes into `PipelineFull`. A transient picture
        // (`refresh_frame_flags == 0`) is never a show-existing target,
        // so nothing is retained for it.
        if info.frame.refresh_frame_flags != 0
            && let Some(retained) = self.retained_dst.get_mut(submitted_setup_dpb)
        {
            *retained = Some(Arc::clone(&lease));
        }
        release_unnamed_retained(&self.slot_mirror, &mut self.retained_dst);
        self.display = (info.frame.render_width, info.frame.render_height);
        Ok(DecodedPicture {
            slot: submitted_setup_dpb,
            output_image,
            semaphore_value: value,
            lease,
        })
    }

    /// Presents a `show_existing_frame` picture again: resolves
    /// `frame_to_show_map_idx` through the slot mirror (visible
    /// `MissingReference` when that slot was never refreshed) and
    /// re-leases the retained DST output of the picture that refreshed
    /// that slot, exactly like FFmpeg's AV1 path (`av1dec.c` replaces the
    /// current frame with the referenced frame and emits its DST
    /// `AVFrame`; no decode, no copy). There is no DPB copy-out and no
    /// new timeline value: the retained lease carries the original
    /// picture's format, image (resting in `VIDEO_DECODE_DST_KHR`,
    /// sampled by the presenter unchanged) and already-signalled
    /// timeline value, so the presenter's semaphore wait and the gate's
    /// `copy_plane0_to_host` readback observe the same pixels the coded
    /// picture produced. No decode is submitted, the mirror and DPB
    /// assignments never change, and no refresh is applied, so a later
    /// picture still resolves the same slot to the same image. The
    /// retained lease is released only when its DPB index is
    /// reallocated as a setup slot or no slot names it (see
    /// `retained_dst`), so the DST image can never be overwritten under
    /// this lease while the slot still resolves to it; output-pool
    /// exhaustion elsewhere surfaces as the usual `PipelineFull` drop on
    /// the coded path, never as a poisoned offer here.
    fn decode_show_existing(&mut self, info: &Av1PictureInfo) -> Result<DecodedPicture> {
        let dpb = self.slot_mirror.resolve_show_existing(&info.frame)?;
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        let Some(lease) = self.retained_dst.get(dpb).and_then(Option::as_ref) else {
            // Unreachable while the retain/release invariant holds (a
            // slot naming `dpb` was refreshed by a retained picture);
            // refuse visibly rather than fall back to copying out of the
            // DPB image, whose transfer-read bytes are not the format's
            // texels on this driver class.
            return unsupported(
                "AV1 show_existing_frame resolves a DPB slot with no retained DST \
                 output to re-present; refusing to copy out of the DPB image",
            );
        };
        let lease = Arc::clone(lease);
        let output_image = lease.image();
        let semaphore_value = lease.semaphore_value();
        // Displaying an existing keyframe refreshes all 8 logical reference
        // slots to that entry (AV1 spec §6.8.2); release any displaced leases.
        if self
            .slot_mirror
            .apply_show_existing_keyframe(info.frame.frame_to_show_map_idx as usize)
        {
            release_unnamed_retained(&self.slot_mirror, &mut self.retained_dst);
        }
        if info.frame.render_width > 0 && info.frame.render_height > 0 {
            self.display = (info.frame.render_width, info.frame.render_height);
        }
        Ok(DecodedPicture {
            slot: dpb,
            output_image,
            semaphore_value,
            lease,
        })
    }

    /// One fenced copy-queue/decode-queue submit for the probe's host
    /// copies: pre-copy barriers, the optional `vkCmdCopyImage`, post-copy
    /// barriers, end, submit (signalling the session timeline at `signal`
    /// when given, at the COPY stage), fence wait. Every submit in this
    /// session is synchronous, so the shared fence is free once the
    /// previous run waited. Test-only since production show-existing
    /// stopped copying out of the DPB (see `decode_show_existing`); the
    /// verification readback (`copy_plane0_to_host`) runs its own shape.
    // Every parameter is a distinct submit input (command buffer, queue,
    // images, both barrier batches, the copy, the signal); bundling them
    // would hide the submit shape callers must stage by hand.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_copy_submit(
        &self,
        commands: vk::CommandBuffer,
        queue: vk::Queue,
        src_image: vk::Image,
        dst_image: vk::Image,
        pre: &[vk::ImageMemoryBarrier2<'_>],
        copy_regions: &[vk::ImageCopy],
        post: &[vk::ImageMemoryBarrier2<'_>],
        signal: Option<u64>,
    ) -> Result<()> {
        // SAFETY: plain Vulkan calls on this session's handles; see
        // `copy_plane0_to_host`'s identical run shape.
        unsafe {
            let device = &self.device;
            device.reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                commands,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if !pre.is_empty() {
                device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(pre),
                );
            }
            if !copy_regions.is_empty() {
                device.cmd_copy_image(
                    commands,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    copy_regions,
                );
                let host_barrier = vk_common::staging_host_read_barrier();
                device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default()
                        .memory_barriers(std::slice::from_ref(&host_barrier)),
                );
            }
            if !post.is_empty() {
                device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(post),
                );
            }
            device.end_command_buffer(commands)?;
            let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.semaphore)
                .value(signal.unwrap_or(0))
                .stage_mask(vk::PipelineStageFlags2::COPY)];
            let mut submit = vk::SubmitInfo2::default().command_buffer_infos(&buffers);
            if signal.is_some() {
                submit = submit.signal_semaphore_infos(&signals);
            }
            self.submit_ctx().submit_sync_fence(queue, submit)?;
            Ok(())
        }
    }

    /// Builds the async decode ring at open (see the H.264 session's).
    fn open_decode_ring(
        &mut self,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<()> {
        // SAFETY: this session's device/pool/mem_props pair; the returned
        // slots are freed by `Drop`.
        self.ring = unsafe {
            vk_common::open_decode_ring(
                &self.device,
                self.pool,
                mem_props,
                profile,
                self.bitstream_capacity,
                (
                    &mut self.bitstream_buffer,
                    &mut self.bitstream_memory,
                    &mut self.bitstream_mapped,
                ),
            )?
        };
        Ok(())
    }

    /// Non-blocking health poll (submit entry): probes every outstanding ring
    /// fence and advances the confirmed count over the signalled prefix.
    fn poll_ring(&mut self) -> Result<u64> {
        Ok(vk_common::poll_ring(
            &self.device,
            &self.ring,
            &mut self.tracker,
            &mut self.submit_scratch.statuses,
        )?)
    }

    /// How many decodes the GPU has confirmed complete, after a non-blocking
    /// poll. Pipeline stall accounting keys off this, not submit returns.
    pub fn confirmed_decoded(&mut self) -> Result<u64> {
        self.poll_ring()
    }

    /// Submit-entry gate for one decode (see the H.264 session's): poll, then
    /// bounded-wait only at ring wrap. Returns the slot to record into.
    fn begin_decode_submit(&mut self) -> Result<usize> {
        vk_common::begin_decode_submit(
            &self.device,
            &self.ring,
            &mut self.tracker,
            &mut self.submit_scratch.statuses,
            || Ok(()),
        )
    }

    /// Bounded-wait every outstanding ring fence, oldest first, confirming
    /// each as it signals.
    fn drain_ring(&mut self) -> Result<()> {
        vk_common::drain_ring(&self.device, &self.ring, &mut self.tracker)?;
        Ok(())
    }

    /// First-use reset (FFmpeg `decode_reset`): an empty coding scope with
    /// `VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR`, submitted and waited before the
    /// first decode.
    fn reset_video_session(&mut self) -> Result<()> {
        // SAFETY: all handles belong to this session's live device.
        unsafe {
            self.submit_ctx().reset_video_session(
                self.commands,
                self.queue,
                &self.video_queue,
                self.video_session,
                self.session_parameters,
            )?;
        }
        Ok(())
    }

    /// Records barriers + begin/decode/end on ring `slot`'s command buffer
    /// and submits it, signalling the timeline semaphore one past
    /// [`Session::signalled`], without waiting for the fence.
    #[allow(clippy::too_many_arguments)]
    fn submit_decode_parts(
        device: &ash::Device,
        queue_lock: *mut std::ffi::c_void,
        fence: vk::Fence,
        fence_in_flight: &AtomicBool,
        ring_slot: &DecodeRingSlot,
        queue: vk::Queue,
        video_queue: &ash::khr::video_queue::DeviceFn,
        decode_queue: &ash::khr::video_decode_queue::DeviceFn,
        video_session: vk::VideoSessionKHR,
        session_parameters: vk::VideoSessionParametersKHR,
        semaphore: vk::Semaphore,
        next_signalled: u64,
        decode_info: &vk::VideoDecodeInfoKHR<'_>,
        reference_slots: &[vk::VideoReferenceSlotInfoKHR<'_>],
        barrier_images: &[(vk::Image, bool, u32)],
        seen: &mut Vec<vk::Image>,
        image_barriers: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    ) -> Result<()> {
        let ctx = QueueSubmitCtx {
            device,
            queue_lock,
            fence,
            fence_in_flight,
        };
        // SAFETY: plain Vulkan calls on this session's handles; the ring
        // slot was proven free by `begin_decode_submit` before staging.
        unsafe {
            ctx.submit_decode(
                &DecodeSubmitTarget {
                    ring_slot,
                    queue,
                    video_queue,
                    decode_queue,
                    video_session,
                    session_parameters,
                    semaphore,
                    next_signalled,
                },
                decode_info,
                reference_slots,
                barrier_images,
                seen,
                image_barriers,
            )?;
        }
        Ok(())
    }

    /// Waits until the timeline semaphore reaches `value`.
    fn wait_timeline(&self, value: u64) -> Result<()> {
        self.submit_ctx().wait_timeline(self.semaphore, value)?;
        Ok(())
    }

    /// Verification-only readback: copies plane 0 of `image` (a just-decoded output) into a
    /// host-visible linear image and returns its display rows tightly packed. The image is
    /// returned to the decode-destination layout before returning. Rows are
    /// `display_width * plane0_bytes_per_sample(output_format)` bytes: 1-byte samples for
    /// 8-bit, 2-byte (16-bit, samples in the high bits) for 10-bit — the layout an FFmpeg
    /// P010 software plane 0 has in memory, rows tight here, linesize-padded there.
    pub fn copy_plane0_to_host(&mut self, image: vk::Image) -> Result<Vec<u8>> {
        // Synchronous readback drains the async ring first (see the H.264
        // session): the copy must not race a decode still writing `image`.
        self.drain_ring()?;
        // SAFETY: all prior decode submits were drained above and every handle
        // below belongs to this session's device.
        let mut pending = std::mem::take(&mut self.pending_staging);
        let plane = unsafe {
            self.submit_ctx().copy_plane0_to_host(
                &ReadbackParams {
                    instance: &self.instance,
                    physical_device: self.physical_device,
                    queue_family: self.queue_family,
                    copy_family: self.copy_family,
                    copy_queue: self.copy_queue,
                    copy_commands: self.copy_commands,
                    coded: self.coded,
                    display: self.display,
                    output_format: self.output_format,
                },
                image,
                &mut pending,
            )
        };
        self.pending_staging = pending;
        Ok(plane?)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let is_lost_av1 = |e: &VkAv1DecodeError| {
            matches!(e, VkAv1DecodeError::Vulkan(vk::Result::ERROR_DEVICE_LOST))
        };
        let is_lost =
            |e: &VkDecodeError| matches!(e, VkDecodeError::Vulkan(vk::Result::ERROR_DEVICE_LOST));
        let timeline_ok = !RingTracker::drop_should_wait_timeline(self.signalled)
            || vk_common::wait_allows_destroy(&self.wait_timeline(self.signalled), is_lost_av1);
        let fence_ok = !self.fence_in_flight.load(Ordering::Acquire)
            || vk_common::wait_allows_destroy(&self.submit_ctx().wait_fence(), is_lost);
        let ring_ok = vk_common::wait_allows_destroy(&self.drain_ring(), is_lost_av1);
        let quiesced = timeline_ok && fence_ok && ring_ok;
        // SAFETY: every handle below was made by this session and is freed
        // at most once, and only when `quiesced` confirmed GPU completion or
        // device loss.
        unsafe {
            vk_common::destroy_session_handles(SessionDropHandles {
                quiesced,
                device: &self.device,
                device_guard: &self.device_guard,
                semaphore_guard: &self.semaphore_guard,
                semaphore: self.semaphore,
                signalled: self.signalled,
                fence_in_flight: self.fence_in_flight.load(Ordering::Acquire),
                video_queue: &self.video_queue,
                ring: &mut self.ring,
                tracker: &mut self.tracker,
                bitstream_buffer: self.bitstream_buffer,
                bitstream_memory: self.bitstream_memory,
                bitstream_mapped: self.bitstream_mapped,
                dpb_images: &mut self.dpb_images,
                output_pool: &self.output_pool,
                pending_staging: &mut self.pending_staging,
                fence: self.fence,
                pool: self.pool,
                commands: self.commands,
                copy_pool: self.copy_pool,
                copy_commands: self.copy_commands,
                video_session: self.video_session,
                session_parameters: self.session_parameters,
                session_memory: &mut self.session_memory,
            });
        }
    }
}

#[cfg(test)]
#[path = "vk_decode_av1_tests.rs"]
mod tests;
