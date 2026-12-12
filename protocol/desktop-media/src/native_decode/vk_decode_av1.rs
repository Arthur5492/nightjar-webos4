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
//! image) and 10-bit 4:2:0 (the two-plane
//! `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16` image, sampled as `R16`/`R16G16`
//! planes; 12-bit and non-4:2:0 chroma are refused here and at the rung
//! predicate, not copied), one sequence per session (a sequence change is
//! `BadParams`),
//! distinct output images only. `show_existing_frame` pictures carry no tile
//! data and the std picture info has no show flag, so they are not submitted:
//! the session resolves `frame_to_show_map_idx` through the slot mirror and
//! materialises that DPB slot into a pooled output image (see
//! `Session::decode_show_existing`): 8-bit pictures copy image→image, while
//! 10-bit pictures copy DPB→staging, software-unpack the packed
//! transfer-read stream and upload expanded planes — on the laptop AMD
//! driver a transfer copy out of a 10-bit DPB image returns packed bytes,
//! not the format's expanded texels (see `show_existing_copy_gate`). The
//! referenced frame is presented again without touching DPB/mirror state.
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
use super::vk_decode::{
    DECODE_RING_DEPTH, DecodeRingSlot, DecodedPicture, DeviceGuard, DeviceOwnership, FreeList,
    OpenSource, OutputLease, OutputMode, PictureSlot, Probe, RingTracker, SemaphoreGuard,
    SessionOpenGuard, SessionOpenParts, SharedDevice, SlotPool, ValidationDiagnostic,
    VkDecodeError, WAIT, align_up_usize, begin_reference_slots, color_range, copy_queue_family,
    describe_component_mapping, destroy_instance_with_validation, dpb_format_features_ok,
    dpb_slot_cap, find_memory_type, format_optimal_features, layered_dpb_required,
    make_bitstream_buffer, make_decode_ring, next_session_generation, output_format_features_ok,
    output_image_count, output_usage_with_storage, plane0_bytes_per_sample, plane0_staging_format,
    probe_device_general, probe_formats_for_profile, ten_bit_two_plane_format,
    vk_validation_extension_listed,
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

/// The session-parameter checks every open runs first: 8- or 10-bit 4:2:0 (the
/// presenter samples the two-plane image of that depth; 12-bit and non-420
/// chroma are refused, never copied), a usable coded extent, a std-mappable
/// profile, and no frame-id numbers (`expectedFrameId` is not exposed by cros â€”
/// module header).
fn open_params(params: &Av1SeqParams) -> Result<(vk::Extent2D, u32)> {
    if !matches!(params.bit_depth, 8 | 10)
        || params.mono_chrome
        || !params.chroma_subsampling_x
        || !params.chroma_subsampling_y
    {
        return bad(
            "only 8- or 10-bit 4:2:0 AV1 opens in the native Vulkan session \
             (12-bit and non-420 chroma are refused here)",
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
    if params.frame_id_numbers_present_flag {
        return bad(
            "AV1 frame_id_numbers_present_flag: expectedFrameId[8] is computed locally \
             by cros-codecs and not exposed on its frame header, so frame-id streams \
             are refused rather than zero-guessed",
        );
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

/// The std `OrderHints[8]`: the low byte of each tracked slot hint in the
/// pre-refresh snapshot (`None` â€” never refreshed â€” reads 0).
fn order_hints_u8(frame: &Av1FrameInfo) -> [u8; 8] {
    std::array::from_fn(|slot| frame.slot_order_hints[slot].map_or(0, |hint| hint as u8))
}

/// A frame's `ref_frame_sign_bias[8]` packed as a bitmask (bit per reference
/// name), stored on the refreshed slot entry at `apply_refresh`.
fn sign_bias_mask(frame: &Av1FrameInfo) -> u8 {
    frame
        .ref_frame_sign_bias
        .iter()
        .enumerate()
        .fold(
            0u8,
            |mask, (name, &bias)| if bias { mask | (1 << name) } else { mask },
        )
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
        if params.frame_id_numbers_present_flag {
            return bad(
                "AV1 frame_id_numbers_present_flag: expectedFrameId[8] is not exposed \
                 by cros-codecs (refused here too, not just at open)",
            );
        }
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
                cdef_y_sec_strength: to_u8s(
                    &frame.cdef.cdef_y_sec_strength,
                    "AV1 cdef_y_sec_strength exceeds u8",
                )?,
                cdef_uv_pri_strength: to_u8s(
                    &frame.cdef.cdef_uv_pri_strength,
                    "AV1 cdef_uv_pri_strength exceeds u8",
                )?,
                cdef_uv_sec_strength: to_u8s(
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
            u8_of(
                frame
                    .superres_denom
                    .checked_sub(8)
                    .ok_or(VkAv1DecodeError::BadParams(
                        "AV1 superres_denom below 8 (coded_denom cannot be built)",
                    ))?,
                "AV1 coded_denom exceeds u8",
            )?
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
                // Frame-id sequences refused above; without them the spec
                // value is all-zero.
                expectedFrameId: [0; 8],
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
/// 4:2:0, the sequence depths (8 or 10 bits), the sequence profile.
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
            return bad("only 8- or 10-bit 4:2:0 AV1 opens in the native Vulkan session");
        }
    };
    Ok((
        vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_AV1)
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(depth)
            .chroma_bit_depth(depth),
        vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::DEFAULT),
        vk::VideoDecodeAV1ProfileInfoKHR::default()
            .std_profile(std_profile)
            .film_grain_support(params.film_grain_params_present),
    ))
}

/// Whether a show-existing copy (referenced DPB slot into a pooled output
/// image) can run on this session's picked formats: identical
/// source/destination formats (the DPB copy-out and the output upload both
/// speak one two-plane format), `TRANSFER_SRC` on the DPB format (the
/// copy-out reads the slot) and `TRANSFER_DST` on the output format (the
/// upload writes it) — both granted at pool creation only when the probed
/// format features carry them, so ordinary decode never regresses on a
/// driver lacking them. A refusal names the exact missing piece. Pure.
///
/// The 10-bit two-plane format cannot take a plain `vkCmdCopyImage` out of
/// the DPB: the format's specified texel layout is expanded — plane 0 has
/// each 10-bit sample in the top 10 bits of a 16-bit word (`code << 6`,
/// bottom 6 bits unused), plane 1 likewise per B/R word — and DST-side
/// transfer reads conform to it, but on the laptop AMD (780M) driver a
/// transfer copy out of a DPB-usage image returns the hardware's packed
/// stream instead (row 0 begins `41 10 04 41 04…` where the lease's
/// expanded samples are `65, 65, 65…`), so a copy would present packed
/// bytes as samples. The earlier blit route through the texture path is
/// removed: the AMD driver advertises neither `BLIT_SRC` nor `BLIT_DST`
/// for this format (the `vk_decode` probe prints the full per-role caps
/// entries), so that route is dead there. 10-bit show-existing therefore
/// software-unpacks (see `unpack_dpb_packed12_plane`): copy the DPB planes
/// to LINEAR staging, unpack the packed stream on the CPU to the expanded
/// words, upload buffer→output. Show-existing is a rare alt-ref
/// presentation, so the CPU cost is acceptable and correctness comes
/// first. FFmpeg needs none of this because it never copies out of the
/// DPB: its AV1 `show_existing_frame` handling re-emits the referenced
/// frame's DST output image directly (`av1dec.c` `show_existing_frame`),
/// with one format serving both session roles
/// (`vulkan_decode.c`: `pictureFormat == referencePictureFormat`) — our
/// lease contract (an output slot returns to the pool when its lease
/// drops) cannot re-lease that DST image, hence the materialising copy.
/// 8-bit sessions keep the proven image→image copy path (one byte per
/// sample: packed and expanded coincide).
fn show_existing_copy_gate(
    dpb_format: vk::Format,
    output_format: vk::Format,
    dpb_transfer_src: bool,
    output_transfer_dst: bool,
) -> Result<()> {
    if dpb_format != output_format {
        return unsupported(format!(
            "AV1 show_existing_frame cannot copy the referenced DPB slot into the \
             output pool: DPB format {} differs from output format {} \
             (the copy-out and upload need one two-plane format)",
            dpb_format.as_raw(),
            output_format.as_raw()
        ));
    }
    if !dpb_transfer_src {
        return unsupported(
            "AV1 show_existing_frame cannot copy the referenced DPB slot: the DPB \
             format features lack TRANSFER_SRC",
        );
    }
    if !output_transfer_dst {
        return unsupported(
            "AV1 show_existing_frame cannot copy the referenced DPB slot: the output \
             format features lack TRANSFER_DST",
        );
    }
    Ok(())
}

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

/// The subresource range a show-existing copy transitions on the DPB side:
/// exactly the one layer being copied. Transitioning the whole layered DPB
/// image (`layer_count = REMAINING_ARRAY_LAYERS`) is not what reference
/// implementations do (FFmpeg's layered copy-out and RetroArch both scope
/// the barrier to the copied layer), and on layered drivers a whole-image
/// layout flip is the part the copy cannot rely on — the copy must name the
/// layer it reads. Pure.
fn show_existing_src_range(layer: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: layer,
        layer_count: 1,
    }
}

/// The `vkCmdCopyImage` regions a show-existing copy records: one region
/// per plane (luma at the coded extent, chroma at the 4:2:0 half extent —
/// both session formats are 2-plane 420, whose plane 1 is `w/2 x h/2`
/// texels), from DPB `layer` into output layer 0. A single `COLOR`-aspect
/// region is not what reference implementations record for a layered DPB
/// copy-out (FFmpeg and RetroArch both copy per plane); on the 10-bit
/// 2-plane format the single-region form is what the laptop AV1-10 gate
/// hashes wrong at exactly the show-existing pictures, while every coded
/// picture (read back per-plane by `copy_plane0_to_host`) matches. Pure.
fn show_existing_copy_regions(layer: u32, coded: vk::Extent2D) -> [vk::ImageCopy; 2] {
    let region = |aspect: vk::ImageAspectFlags, extent: vk::Extent2D| vk::ImageCopy {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: 0,
            base_array_layer: layer,
            layer_count: 1,
        },
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
    };
    [
        region(vk::ImageAspectFlags::PLANE_0, coded),
        region(
            vk::ImageAspectFlags::PLANE_1,
            vk::Extent2D {
                width: coded.width.div_ceil(2),
                height: coded.height.div_ceil(2),
            },
        ),
    ]
}

/// Bytes one packed row of `samples_per_row` samples occupies in the DPB
/// transfer-read stream: 12 bits per sample, rounded up to whole bytes.
/// Pure.
fn packed12_row_bytes(samples_per_row: usize) -> usize {
    samples_per_row.saturating_mul(12).div_ceil(8)
}

/// Unpacks one DPB plane's transfer-read staging rows to the format's
/// specified expanded layout: each row of `packed` (strided by `pitch`
/// bytes, the LINEAR staging pitch) holds `texels_per_row *
/// components_per_texel` samples as continuous LSB-first 12-bit fields;
/// each field masked to 10 bits is the sample code, written back expanded
/// (`code << 6`, little-endian — plane 0's top-10-bits-of-u16 layout, and
/// plane 1's per-B/R-word layout in texel order). Rows are independent
/// bitstreams (field alignment resets at every row start, matching how
/// the copy engine writes packed rows into the staging pitch).
///
/// Identification (laptop AMD 780M, format
/// `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`): row 0 staging bytes begin
/// `41 10 04 41 04…` while the same picture's DST lease samples begin
/// `65, 65, 65…`; the first three samples decode exactly under this
/// layout (`41 10 04 41 …` → masked codes 65, 65, 65), where LSB-first
/// continuous 10-bit packing gives `[65, 260, 16, 17]` and the specified
/// expanded-u16 read gives ~0% (see the probe's candidate scoring, which
/// prints every interpretation's match rate on the laptop run and gates
/// this unpack against the lease). A row too short for its samples is a
/// visible `Overflow`, never silently zero-padded. Pure CPU logic.
fn unpack_dpb_packed12_plane(
    packed: &[u8],
    pitch: usize,
    texels_per_row: usize,
    rows: usize,
    components_per_texel: usize,
) -> Result<Vec<u8>> {
    let samples_per_row = texels_per_row
        .checked_mul(components_per_texel)
        .ok_or(VkAv1DecodeError::Overflow)?;
    let needed = packed12_row_bytes(samples_per_row);
    let mut out = Vec::with_capacity(
        samples_per_row
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(2))
            .ok_or(VkAv1DecodeError::Overflow)?,
    );
    for y in 0..rows {
        let start = y.checked_mul(pitch).ok_or(VkAv1DecodeError::Overflow)?;
        let end = start
            .checked_add(needed)
            .filter(|end| *end <= packed.len())
            .ok_or(VkAv1DecodeError::Overflow)?;
        let row = &packed[start..end];
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        let mut decoded = 0usize;
        for &byte in row {
            if decoded >= samples_per_row {
                break;
            }
            acc |= u32::from(byte) << bits;
            bits += 8;
            while bits >= 12 && decoded < samples_per_row {
                let code = (acc & 0xFFF) & 0x3FF;
                out.extend_from_slice(&((code as u16) << 6).to_le_bytes());
                acc >>= 12;
                bits -= 12;
                decoded += 1;
            }
        }
        if decoded != samples_per_row {
            return Err(VkAv1DecodeError::Overflow);
        }
    }
    Ok(out)
}

/// The `vkCmdCopyBufferToImage` regions the 10-bit show-existing upload
/// records: tight expanded plane 0 at the coded extent, then tight
/// expanded plane 1 (B/R words interleaved per texel) at the 4:2:0 half
/// extent, both from the one staging buffer (`plane1_offset` = plane 0's
/// expanded byte length). Pure.
fn show_existing_upload_regions(
    plane1_offset: u64,
    coded: vk::Extent2D,
) -> [vk::BufferImageCopy; 2] {
    let region =
        |aspect: vk::ImageAspectFlags, offset: u64, extent: vk::Extent2D| vk::BufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            },
        };
    [
        region(vk::ImageAspectFlags::PLANE_0, 0, coded),
        region(
            vk::ImageAspectFlags::PLANE_1,
            plane1_offset,
            vk::Extent2D {
                width: coded.width.div_ceil(2),
                height: coded.height.div_ceil(2),
            },
        ),
    ]
}

/// Pure per-picture submit gates that need no session: show-existing
/// pictures carry no tile data and the std struct has no show flag, so they
/// refuse visibly here (the decode submit path); `Session::decode_picture`
/// routes them to the show-existing copy before this gate. The tile grid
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

fn pack_av1_bitstream(au: &[u8], info: &Av1PictureInfo, out: &mut Vec<u8>) -> Result<PackedAv1> {
    let header_range = info.frame.header_obu_range.clone();
    let header_bytes = au
        .get(header_range.clone())
        .ok_or(VkAv1DecodeError::Overflow)?;
    let frame_header_offset = u32::try_from(out.len()).map_err(|_| VkAv1DecodeError::Overflow)?;
    out.extend_from_slice(header_bytes);
    // Frame-OBU form: the single tile group's range sits inside the header
    // OBU, so nothing more is packed â€” tile offsets address the OBU itself.
    let embedded = info.tile_groups.len() == 1
        && info.tile_groups[0].obu_range.start >= header_range.start
        && info.tile_groups[0].obu_range.end <= header_range.end;
    let mut tile_offsets = Vec::new();
    let mut tile_sizes = Vec::new();
    let mut expect_index: u32 = 0;
    for group in &info.tile_groups {
        // Where this group's bytes sit in the packed buffer and in the AU:
        // for the embedded frame-OBU form the group is inside the already
        // packed header OBU; otherwise the group OBU is appended whole here.
        let (packed_base, au_base) = if embedded {
            (frame_header_offset as usize, header_range.start)
        } else {
            let base = out.len();
            out.extend_from_slice(
                au.get(group.obu_range.clone())
                    .ok_or(VkAv1DecodeError::Overflow)?,
            );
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
    /// verify copy, show-existing copy): fence-waited in place, never decodes.
    commands: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_commands: vk::CommandBuffer,
    /// The auxiliary path's fence (see `commands`).
    fence: vk::Fence,
    /// The fully-async decode ring (see the H.264 session's).
    ring: Vec<DecodeRingSlot>,
    /// In-flight accounting for `ring` (see `vk_decode::RingTracker`).
    tracker: RingTracker,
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
    /// Whether the show-existing DPB->output copy can run (each pool was
    /// created with the matching transfer usage only when the probed format
    /// features carried it; see `show_existing_copy_gate`).
    dpb_transfer_src: bool,
    output_transfer_dst: bool,
    coded: vk::Extent2D,
    display: (u32, u32),
    /// The `maxActiveReferencePictures` this session was created with: a
    /// picture naming more distinct active references is refused before submit.
    active_reference_pictures: u32,
    slot_mirror: Av1SlotMirror,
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
        // SAFETY: plain Vulkan calls on handles made here (an owned open) or
        // lent by the caller (a shared open, whose instance/device this
        // function never destroys); the returned Session's Drop frees
        // everything it created, in creation order.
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
                        VkAv1DecodeError::Unsupported(format!(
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
                    // Env-gated diagnostic (owned opens only, see `vk_decode`).
                    let validation_wanted = vk_validation_extension_listed(&entry);
                    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
                    let mut create_info = vk::InstanceCreateInfo::default().application_info(&app);
                    let validation_names = [ash::ext::debug_utils::NAME.as_ptr()];
                    if validation_wanted {
                        create_info = create_info.enabled_extension_names(&validation_names);
                    }
                    let instance = entry.create_instance(&create_info, None).map_err(|e| {
                        VkAv1DecodeError::Unsupported(format!(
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
                            return Err(VkAv1DecodeError::Vulkan(e));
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
            let Some((physical, probe, dpb_props, output_props, mode, queue_family)) = chosen
            else {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return match first_refusal {
                    Some(why) => unsupported(why),
                    None => unsupported(
                        "no Vulkan device offers VK_KHR_video_decode_queue + \
                         VK_KHR_video_decode_av1 with an AV1 decode queue family \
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
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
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
            let coded = match av1_session_extent(
                coded,
                probe.min_coded,
                probe.max_coded,
                probe.granularity,
            ) {
                Some(aligned) => aligned,
                None => {
                    if owned {
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return unsupported(format!(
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
                    ));
                }
            };
            // Refuse visibly when the clamped active-reference count would
            // fall below what AV1 needs (see `av1_active_limit`), instead of
            // silently creating a session a multi-reference picture cannot use.
            // The session itself is created at the caps maxima below, so only
            // the refusal matters here.
            let _active_limit = match av1_active_limit(
                probe.max_active_reference_pictures,
                probe.max_dpb_slots,
                needed_dpb,
            ) {
                Ok(active) => active,
                Err(e) => {
                    if owned {
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return Err(e);
                }
            };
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
                    EXTENSIONS_AV1.iter().map(|name| name.as_ptr()).collect();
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
                // A null entry point means the shared device lacks the video
                // extensions.
                let missing = [
                    (
                        "vkCreateVideoSessionKHR",
                        (video_queue.create_video_session_khr as usize),
                    ),
                    (
                        "vkCreateVideoSessionParametersKHR",
                        (video_queue.create_video_session_parameters_khr as usize),
                    ),
                    (
                        "vkCmdDecodeVideoKHR",
                        (decode_queue.cmd_decode_video_khr as usize),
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
                if owned {
                    device.destroy_device(None);
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(format!(
                    "picked picture formats lack the required optimal-tiling decode features \
                     (dpb 0x{:x} must carry VIDEO_DECODE_DPB|VIDEO_DECODE_OUTPUT, output 0x{:x} \
                     must carry VIDEO_DECODE_OUTPUT); caps were: {}",
                    dpb_features.as_raw(),
                    output_features.as_raw(),
                    probe.describe()
                ));
            }
            let std_params = match OwnedStdAv1Params::build(params) {
                Ok(std_params) => std_params,
                Err(e) => {
                    if owned {
                        device.destroy_device(None);
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return Err(e);
                }
            };
            // AV1 signals no max DPB: the need is the fixed 8 reference slots
            // (module header) plus one transient image for pictures that refresh
            // nothing but still need a reconstructed-picture DPB image, clamped to
            // what the device offers. Cap at MAX_DPB_SLOTS (60, see vk_decode):
            // outputs are slots + 2 = 62 at most, below the presenter's 64-image
            // wrap cache.
            let slots = (needed_dpb + 1).clamp(1, dpb_slot_cap(probe.max_dpb_slots));
            // The session is created at the caps maxima (FFmpeg
            // `libavcodec/vulkan_decode.c:1359-1361` in master:
            // `maxCodedExtent`/`maxDpbSlots`/`maxActiveReferencePictures`
            // straight from `VkVideoCapabilitiesKHR`, see
            // `vk_decode::Session::open_inner`), while the picture pools
            // below stay sized to the stream (`slots`, `coded`) ÔÇö a session
            // created at stream size is exactly the shape some drivers fault
            // on at the first decode.
            // The profile chain also goes into every picture image's
            // `VkVideoProfileListInfoKHR` (VUID-VkImageCreateInfo-usage-04815).
            let (profile, mut usage_info, mut av1_profile) = video_profile_av1(params)?;
            let profile = profile
                .push_next(&mut usage_info)
                .push_next(&mut av1_profile);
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
                    if owned {
                        device.destroy_device(None);
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return unsupported(format!(
                        "vkCreateVideoSessionKHR refused ({result}); caps were: {}",
                        probe.describe()
                    ));
                }
                session
            };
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
                    if owned {
                        device.destroy_device(None);
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return Err(VkAv1DecodeError::Vulkan(result));
                }
                parameters
            };
            // Session memory: query, allocate HOST or DEVICE_LOCAL per
            // requirement, bind.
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
                if owned {
                    device.destroy_device(None);
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return Err(VkAv1DecodeError::Vulkan(result));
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
                if owned {
                    device.destroy_device(None);
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return Err(VkAv1DecodeError::Vulkan(result));
            }
            requirements.truncate(memory_count as usize);
            eprintln!(
                "nightjar vk_decode_av1: {} video-session memory requirements (bind indices {:?}, sizes {:?})",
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
                // Reverse creation order: parameters and session die before the
                // memory bound into the session is freed.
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
                for memory in session_memory {
                    device.free_memory(memory, None);
                }
                if owned {
                    device.destroy_device(None);
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return Err(VkAv1DecodeError::Vulkan(result));
            }
            // Timeline semaphore, command pools, fence, bitstream buffer. The
            // video session/parameters/memory already exist here (and the owned
            // device/instance), so every handle is recorded into the armed
            // SessionOpenGuard as it is created: any failure return below runs
            // its Drop, which destroys exactly what exists, in reverse order.
            // On success `disarm` transfers ownership to the Session.
            let mut open_guard = SessionOpenGuard::new(
                &device,
                &video_queue,
                &instance,
                std::mem::take(&mut validation),
                owned,
                video_session,
                session_parameters,
                session_memory,
            );
            let mut type_info =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let semaphore = match device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut type_info),
                None,
            ) {
                Ok(semaphore) => semaphore,
                Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
            };
            open_guard.record_semaphore(semaphore);
            let pool = match device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            ) {
                Ok(pool) => pool,
                Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
            };
            open_guard.record_pool(pool);
            let commands = match device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(buffers) => match buffers.first() {
                    Some(&commands) => commands,
                    None => {
                        return unsupported(
                            "the driver allocated no command buffer for the decode pool",
                        );
                    }
                },
                Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
            };
            open_guard.record_commands(commands);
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
                    Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
                }
            };
            open_guard.record_copy_pool(copy_pool);
            let copy_commands = match device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(copy_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(buffers) => match buffers.first() {
                    Some(&copy_commands) => copy_commands,
                    None => {
                        return unsupported(
                            "the driver allocated no command buffer for the copy pool",
                        );
                    }
                },
                Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
            };
            open_guard.record_copy_commands(copy_commands);
            let fence = match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(fence) => fence,
                Err(e) => return Err(VkAv1DecodeError::Vulkan(e)),
            };
            open_guard.record_fence(fence);
            // Bitstream staging buffer (host-visible; packed AU tiles land here),
            // sized up to the driver's size alignment so the padded
            // `srcBufferRange` always fits the allocation (FFmpeg aligns the
            // range the same way, `libavcodec/vulkan_decode.c:461-462,500-502`).
            // `make_bitstream_buffer` cleans up its own partial failure.
            let bitstream_capacity = align_up_usize(
                bitstream_capacity,
                probe.min_bitstream_size_alignment as usize,
            )
            .ok_or(VkAv1DecodeError::Overflow)?;
            let (bitstream_buffer, bitstream_memory, bitstream_mapped) =
                make_bitstream_buffer(&device, &mem_props, bitstream_capacity)?;
            open_guard.record_bitstream(bitstream_buffer, bitstream_memory, bitstream_mapped);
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
            // Show-existing copies read the DPB pool and write the output pool
            // (`Session::decode_show_existing`): grant each pool its transfer
            // usage only when the probed optimal-tiling features carry it, so
            // pool creation never regresses on a driver lacking them (the
            // show-existing copy then refuses visibly instead).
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
                ring: Vec::new(),
                tracker: RingTracker::new(),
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
                // Distinct DPB images are reference slots *and* the setup-slot
                // reconstruction target, so they carry DPB|DST (the format
                // itself was probed with the DPB usage alone, because a
                // combined DPB|DST usage query is refused by some drivers ÔÇö
                // see `vk_decode::probe_formats_for_profile`).
                dpb_usage_flags: match mode {
                    OutputMode::Distinct => {
                        let mut usage = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                            | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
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
            session.open_decode_ring(&mem_props)?;
            // First-use reset on the decode queue before any decode (FFmpeg
            // `decode_reset`; see `vk_decode::Session::open_inner`).
            session.reset_video_session()?;
            session.make_picture_pools(slots, &mem_props, &probe, &profile)?;
            Ok(session)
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
        // SAFETY: handles made by this session; the transition is fenced and
        // waited here.
        unsafe {
            let mut dpb_images = Vec::new();
            if self.is_layered() {
                // Layered DPB (FFmpeg `libavcodec/vulkan_decode.c:1410-1411,
                // 1415-1464` in master): ONE image with
                // `arrayLayers = maxDpbSlots` from caps and a single 2D-array
                // view; each slot's picture resource selects its layer via
                // `baseArrayLayer = slot`.
                dpb_images.push(self.make_picture_image(
                    self.format,
                    self.dpb_create_flags,
                    self.dpb_usage_flags,
                    dpb_view_usage,
                    self.dpb_component_mapping,
                    self.layered_array_layers,
                    mem_props,
                    profile,
                    None,
                )?);
            } else {
                for _ in 0..slots {
                    dpb_images.push(self.make_picture_image(
                        self.format,
                        self.dpb_create_flags,
                        self.dpb_usage_flags,
                        dpb_view_usage,
                        self.dpb_component_mapping,
                        1,
                        mem_props,
                        profile,
                        None,
                    )?);
                }
            }
            self.dpb_images = dpb_images;
            let mut output_handles: Vec<vk::Image> = Vec::new();
            if self.mode == OutputMode::Distinct {
                // Slots + 2: the presenter holds the shown frame while the
                // next decodes. Output slots enter the shared pool owning their
                // image and the session semaphore guard.
                let outputs = output_image_count(slots);
                let mut output_slots: Vec<Arc<PictureSlot>> = Vec::new();
                for _ in 0..outputs {
                    output_slots.push(Arc::new(self.make_picture_image(
                        self.output_format,
                        self.output_create_flags,
                        self.output_usage_flags,
                        vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR,
                        self.output_component_mapping,
                        1,
                        mem_props,
                        profile,
                        Some(Arc::clone(&self.semaphore_guard)),
                    )?));
                }
                output_handles = output_slots.iter().map(|slot| slot.image).collect();
                self.output_pool = Arc::new(FreeList::new(output_slots));
            }
            eprintln!(
                "nightjar vk_decode_av1: session open on {:?}: mode={} dpb_format={} \
                 output_format={} dpb_create_flags={:#x} output_create_flags={:#x} \
                 slots={} layered_dpb={} (array_layers={}) coded={}x{} \
                 dpb_mapping={} output_mapping={} caps: {}",
                probe.device_name,
                self.mode,
                self.format.as_raw(),
                self.output_format.as_raw(),
                self.dpb_create_flags.as_raw(),
                self.output_create_flags.as_raw(),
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
                self.device.reset_fences(&[self.fence])?;
                self.submit2(self.queue, &[submit], self.fence)?;
                self.wait_fence()?;
            }
            Ok(())
        }
    }

    /// Creates one coded-size picture image (+ memory + whole-picture view)
    /// at `format`. `semaphore_guard` is the session timeline semaphore for output
    /// slots, `None` for session-owned DPB slots (see
    /// `vk_decode::Session::make_picture_image`).
    // Every parameter is a distinct VkImageCreateInfo input; bundling them would hide the create call.
    #[allow(clippy::too_many_arguments)]
    fn make_picture_image(
        &self,
        format: vk::Format,
        create_flags: vk::ImageCreateFlags,
        usage: vk::ImageUsageFlags,
        view_usage: vk::ImageUsageFlags,
        component_mapping: vk::ComponentMapping,
        array_layers: u32,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        profile: &vk::VideoProfileInfoKHR<'_>,
        semaphore_guard: Option<Arc<SemaphoreGuard>>,
    ) -> Result<PictureSlot> {
        debug_assert!(
            usage.contains(view_usage),
            "a picture view's usage is a subset of its image's"
        );
        // SAFETY: plain Vulkan calls on this session's device.
        unsafe {
            // Picture images must carry their video profile
            // (VUID-VkImageCreateInfo-usage-04815).
            let mut profile_list =
                vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(profile));
            let info = vk::ImageCreateInfo::default()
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
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .flags(create_flags)
                .push_next(&mut profile_list);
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
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(image, memory, 0) {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
                return Err(VkAv1DecodeError::Vulkan(e));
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
            let view = match self.device.create_image_view(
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
            ) {
                Ok(view) => view,
                Err(e) => {
                    // Image first, then its bound memory (nothing else owns them yet).
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            Ok(PictureSlot {
                image,
                memory,
                view,
                semaphore_guard,
                device_guard: Arc::clone(&self.device_guard),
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
    /// in separate mode (FFmpeg `libavcodec/vulkan_av1.c` in master:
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
        // show flag): present the referenced DPB slot again through the
        // output pool instead (see `decode_show_existing`).
        if info.frame.show_existing_frame {
            return self.decode_show_existing(info);
        }
        check_picture_submittable(info, au.len())?;
        let std_picture = OwnedStdAv1Picture::build(info)?;
        // Pack the header/tile data into the staging buffer and copy it out.
        let mut packed: Vec<u8> = Vec::with_capacity(self.bitstream_capacity.min(1 << 20));
        let packed_pic = pack_av1_bitstream(au, info, &mut packed)?;
        let alignment = self.min_bitstream_size_alignment;
        let padded = packed.len().div_ceil(alignment as usize) * alignment as usize;
        if padded > self.bitstream_capacity {
            return unsupported(format!(
                "access unit packs to {padded} bytes, over the {}-byte bitstream buffer",
                self.bitstream_capacity
            ));
        }
        // Claim the next ring slot before touching its bitstream buffer (see
        // the H.264 session): poll, and bounded-wait only at ring wrap.
        let ring_slot = self.begin_decode_submit()?;
        // SAFETY: the staging buffer is ours, host-visible and coherent, and
        // this call is the only writer; the copy finishes before the submit
        // below. Its slot's previous submit confirmed above.
        unsafe {
            let mapped = self.ring[ring_slot].bitstream_mapped;
            ptr::copy_nonoverlapping(packed.as_ptr(), mapped, packed.len());
            if padded > packed.len() {
                ptr::write_bytes(mapped.add(packed.len()), 0, padded - packed.len());
            }
        }
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        // Take a free output slot before allocation/refresh (the mirror's
        // allocation already excludes live references, so no listed slot can be
        // evicted into the current picture): any error below drops the lease,
        // which returns the slot to the pool.
        let Some(output_slot) = self.output_pool.take() else {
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
        // References resolve against the mirror as it stands before this
        // picture's refresh; allocation likewise (both read-only here). The
        // plan is the single allocation authority: the setup slot submitted
        // below is built from `plan.setup_dpb`, and the refresh is applied
        // with the index read back from that submitted slot.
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
        let setup_dpb = plan.setup_dpb;
        // Reference infos, one per distinct DPB image, in name order, each
        // from the reference picture's tracked entry — including its whole
        // stored sign-bias mask (see `build_reference_info`).
        let mut std_references: Vec<StdVideoDecodeAV1ReferenceInfo> = Vec::new();
        let mut dpb_slot_infos: Vec<vk::VideoDecodeAV1DpbSlotInfoKHR> = Vec::new();
        let mut resources: Vec<vk::VideoPictureResourceInfoKHR<'static>> = Vec::new();
        for &dpb in ref_dpbs {
            resources.push(self.dpb_picture_resource(dpb));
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
            dpb_slot_infos.push(vk::VideoDecodeAV1DpbSlotInfoKHR::default());
        }
        let mut slots: Vec<vk::VideoReferenceSlotInfoKHR> = Vec::new();
        for (index, &dpb) in ref_dpbs.iter().enumerate() {
            slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(dpb as i32)
                    .picture_resource(&resources[index]),
            );
        }
        for (index, std_reference) in std_references.iter().enumerate() {
            dpb_slot_infos[index] =
                vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(std_reference);
        }
        let mut reference_slots = Vec::new();
        for (index, slot) in slots.iter().enumerate() {
            let mut chained = *slot;
            chained.p_next = ptr::from_ref(&dpb_slot_infos[index]).cast_mut().cast();
            reference_slots.push(chained);
        }
        // `vkCmdDecodeVideoKHR` requires pSetupReferenceSlot whenever
        // `maxDpbSlots > 0`; the setup DPB image above is always allocated (a
        // transient one for pictures that refresh nothing). The slot is activated
        // only if the frame's refresh flags request reference picture setup.
        let setup_resource = self.dpb_picture_resource(setup_dpb);
        let setup_reference = build_setup_reference_info(&info.frame);
        let setup_dpb_slot_info =
            vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&setup_reference);
        let mut setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(setup_dpb as i32)
            .picture_resource(&setup_resource);
        setup_slot.p_next = ptr::from_ref(&setup_dpb_slot_info).cast_mut().cast();
        // The setup index actually submitted, read back from the slot struct:
        // the mirror refresh below applies with this value (and the probe
        // asserts it against the planner), never a second allocation choice.
        let submitted_setup_dpb = usize::try_from(setup_slot.slot_index)
            .expect("the submitted setup slot index comes from plan_av1_setup (>= 0)");
        debug_assert_eq!(submitted_setup_dpb, setup_dpb);
        // Bind the reconstructed picture's resource in the coding scope as an
        // inactive reference (slotIndex -1) unless already active (see the H.264
        // session); the decode activates the DPB slot inside the scope.
        let begin_reference_slots = begin_reference_slots(&reference_slots, setup_slot);
        let output_resource = self.picture_resource(&output_slot);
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
            .reference_slots(&reference_slots)
            .push_next(&mut av1_picture);
        decode_info.dst_picture_resource = output_resource;
        decode_info.p_setup_reference_slot = ptr::from_ref(&setup_slot);
        // Per-decode barrier images (FFmpeg `libavcodec/vulkan_decode.c:529-627`
        // in master): the setup DPB image, every reference DPB image, and the
        // distinct output image. Duplicates (the layered image, a slot that is
        // both setup and reference) are dropped inside `submit_decode`.
        let (setup_image, setup_layers) = self.dpb_image_and_layers(setup_dpb);
        let mut barrier_images: Vec<(vk::Image, bool, u32)> =
            vec![(setup_image, true, setup_layers)];
        for &dpb in ref_dpbs {
            let (image, layers) = self.dpb_image_and_layers(dpb);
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
    /// `MissingReference` when that slot was never refreshed), copies the
    /// referenced DPB slot into a pooled output image on the copy queue and
    /// leases that output exactly like a decoded picture (new timeline
    /// value; the copy submits themselves are waited in place, after draining
    /// the decode ring). No decode is submitted, the mirror and
    /// DPB assignments never change, and no refresh is applied, so a later
    /// picture still resolves the same slot to the same image. The copy
    /// (rather than leasing the DPB image itself) keeps the presenter's
    /// contract: pooled outputs are mutable/sampled images resting in
    /// `VIDEO_DECODE_DST_KHR`, are never overwritten while leased, and the
    /// DPB slot stays available as a reference/setup slot.
    fn decode_show_existing(&mut self, info: &Av1PictureInfo) -> Result<DecodedPicture> {
        let dpb = self.slot_mirror.resolve_show_existing(&info.frame)?;
        show_existing_copy_gate(
            self.format,
            self.output_format,
            self.dpb_transfer_src,
            self.output_transfer_dst,
        )?;
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        let Some(output_slot) = self.output_pool.take() else {
            return Err(VkAv1DecodeError::PipelineFull);
        };
        let value = self.signalled + 1;
        let lease = Arc::new(OutputLease::new(
            Arc::clone(&output_slot),
            value,
            self.queue_family,
            self.output_format,
            self.generation,
            Arc::clone(&self.output_pool),
        ));
        let output_image = output_slot.image;
        // The copy reads the referenced DPB slot: drain any still-outstanding
        // ring decodes first (bounded fence waits), so the slot's last decode
        // has completed before the copy's barriers observe it — exactly the
        // ordering the synchronous session got from its per-picture waits.
        self.drain_ring()?;
        // Any error below drops `lease` (and with it the output slot back to
        // the pool); the copy helper best-effort restores pool layouts and
        // has already advanced `signalled` if its timeline signal landed.
        // 10-bit pictures software-unpack through staging (a plain copy
        // would present the DPB's packed transfer-read stream as expanded
        // samples — see `show_existing_copy_gate`); 8-bit pictures keep the
        // direct image→image copy (packed and expanded coincide).
        if ten_bit_two_plane_format(self.format) {
            self.copy_dpb_slot_to_output_unpacked(dpb, output_image, value)?;
        } else {
            self.copy_dpb_slot_to_output(dpb, output_image, value)?;
        }
        debug_assert_eq!(self.signalled, value, "the copy signalled the timeline");
        // The copy's submits are fence-waited in place (`run_copy_submit`), so
        // the timeline signal has landed by here: confirm synchronously
        // instead of tracker-recording a ring submit that never happened.
        self.tracker.note_synchronous(value);
        if info.frame.render_width > 0 && info.frame.render_height > 0 {
            self.display = (info.frame.render_width, info.frame.render_height);
        }
        Ok(DecodedPicture {
            slot: dpb,
            output_image,
            semaphore_value: value,
            lease,
        })
    }

    /// One fenced copy-queue/decode-queue submit for the show-existing copy:
    /// pre-copy barriers, the optional `vkCmdCopyImage`, post-copy barriers,
    /// end, submit (signalling the session timeline at `signal` when given,
    /// at the COPY stage), fence wait. Every submit in this session is
    /// synchronous, so the shared fence is free once the previous run waited.
    // Every parameter is a distinct submit input (command buffer, queue,
    // images, both barrier batches, the copy, the signal); bundling them
    // would hide the submit shape callers must stage by hand.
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
            device.reset_fences(&[self.fence])?;
            self.submit2(queue, &[submit], self.fence)?;
            self.wait_fence()
        }
    }

    /// The buffer-upload twin of `run_copy_submit` (same barrier/submit
    /// shape, signal at the COPY stage): records `vkCmdCopyBufferToImage`
    /// between the transfer layouts. The 10-bit show-existing unpack path
    /// uploads its CPU-expanded planes through here (see
    /// `copy_dpb_slot_to_output_unpacked`); with empty `regions` it is a
    /// barrier-only submit (the family hand-off halves).
    #[allow(clippy::too_many_arguments)]
    fn run_buffer_submit(
        &self,
        commands: vk::CommandBuffer,
        queue: vk::Queue,
        buffer: vk::Buffer,
        dst_image: vk::Image,
        pre: &[vk::ImageMemoryBarrier2<'_>],
        regions: &[vk::BufferImageCopy],
        post: &[vk::ImageMemoryBarrier2<'_>],
        signal: Option<u64>,
    ) -> Result<()> {
        // SAFETY: plain Vulkan calls on this session's handles; see
        // `run_copy_submit`'s identical run shape.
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
            if !regions.is_empty() {
                device.cmd_copy_buffer_to_image(
                    commands,
                    buffer,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regions,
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
            device.reset_fences(&[self.fence])?;
            self.submit2(queue, &[submit], self.fence)?;
            self.wait_fence()
        }
    }

    /// The 8-bit show-existing copy: copies DPB slot `dpb` into pooled
    /// output `dst_image` and signals the session timeline at `value` from
    /// the copying submit (10-bit pictures take
    /// `copy_dpb_slot_to_output_unpacked` instead). Both pools rest
    /// in their decode layouts (`VIDEO_DECODE_DPB_KHR` / `VIDEO_DECODE_DST_KHR`,
    /// decode-family owned) and are returned there: on the copy queue when it
    /// shares the decode family, otherwise behind the same release/acquire
    /// family hand-off `copy_plane0_to_host` runs (each submit fenced, so the
    /// hand-off stages are exact). `self.signalled` advances the moment the
    /// signalling submit completes, so a later hand-off failure cannot make
    /// the next submit re-signal the same timeline value. A failure after
    /// the images left their pool layouts gets one best-effort restore
    /// toward them (secondary errors ignored): the caller treats any error
    /// here as fatal to the session, which is then dropped.
    fn copy_dpb_slot_to_output(
        &mut self,
        dpb: usize,
        dst_image: vk::Image,
        value: u64,
    ) -> Result<()> {
        let (src_image, _) = self.dpb_image_and_layers(dpb);
        let (_, src_layer) = self.dpb_view_and_layer(dpb);
        // Per-layer barrier range and per-plane copy regions (see
        // `show_existing_src_range`/`show_existing_copy_regions`): the
        // whole-image `REMAINING_ARRAY_LAYERS` transition plus a single
        // COLOR-aspect region is the form the laptop AV1-10 gate hashes
        // wrong at exactly the show-existing pictures.
        let src_range = show_existing_src_range(src_layer);
        let dst_range = color_range();
        let copy_regions = show_existing_copy_regions(src_layer, self.coded);
        // 8-bit only: `decode_show_existing` routes 10-bit pictures to the
        // staging-unpack path (see `copy_dpb_slot_to_output_unpacked`),
        // because a copy out of a 10-bit DPB image returns packed bytes,
        // not the format's expanded texels (see `show_existing_copy_gate`).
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
        const DECODE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::VIDEO_DECODE_KHR;
        let read_write =
            vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        const WRITE: vk::AccessFlags2 = vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        const COPY_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COPY;
        const TREAD: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_READ;
        const TWRITE: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_WRITE;
        let dpb_layout = pool_initial_layout(true);
        let dst_layout = pool_initial_layout(false);
        let ignored = vk::QUEUE_FAMILY_IGNORED;
        // Hand-off progress for the best-effort restore: 0 = pool layouts,
        // 1 = released to the copy family, 2 = copied and released back,
        // 3 = acquired back on the decode family (done).
        let mut stage = 0u8;
        let result = if self.copy_family == self.queue_family {
            let pre = [
                barrier(
                    src_image,
                    src_range,
                    DECODE,
                    read_write,
                    COPY_STAGE,
                    TREAD,
                    dpb_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ignored,
                    ignored,
                ),
                barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    COPY_STAGE,
                    TWRITE,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ignored,
                    ignored,
                ),
            ];
            let post = [
                barrier(
                    src_image,
                    src_range,
                    COPY_STAGE,
                    TREAD,
                    DECODE,
                    read_write,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dpb_layout,
                    ignored,
                    ignored,
                ),
                barrier(
                    dst_image,
                    dst_range,
                    COPY_STAGE,
                    TWRITE,
                    DECODE,
                    WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_layout,
                    ignored,
                    ignored,
                ),
            ];
            let done = self.run_copy_submit(
                self.copy_commands,
                self.copy_queue,
                src_image,
                dst_image,
                &pre,
                &copy_regions,
                &post,
                Some(value),
            );
            if done.is_ok() {
                stage = 3;
                self.signalled = value;
            }
            done
        } else {
            let release = [
                barrier(
                    src_image,
                    src_range,
                    DECODE,
                    read_write,
                    COPY_STAGE,
                    TREAD,
                    dpb_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.queue_family,
                    self.copy_family,
                ),
                barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    COPY_STAGE,
                    TWRITE,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    self.queue_family,
                    self.copy_family,
                ),
            ];
            let mut done = self.run_copy_submit(
                self.commands,
                self.queue,
                src_image,
                dst_image,
                &release,
                &[],
                &[],
                None,
            );
            if done.is_ok() {
                stage = 1;
                let acquire = [
                    barrier(
                        src_image,
                        src_range,
                        COPY_STAGE,
                        TREAD,
                        COPY_STAGE,
                        TREAD,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.queue_family,
                        self.copy_family,
                    ),
                    barrier(
                        dst_image,
                        dst_range,
                        COPY_STAGE,
                        TWRITE,
                        COPY_STAGE,
                        TWRITE,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        self.queue_family,
                        self.copy_family,
                    ),
                ];
                let release_back = [
                    barrier(
                        src_image,
                        src_range,
                        COPY_STAGE,
                        TREAD,
                        DECODE,
                        read_write,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                    barrier(
                        dst_image,
                        dst_range,
                        COPY_STAGE,
                        TWRITE,
                        DECODE,
                        WRITE,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                ];
                done = self.run_copy_submit(
                    self.copy_commands,
                    self.copy_queue,
                    src_image,
                    dst_image,
                    &acquire,
                    &copy_regions,
                    &release_back,
                    Some(value),
                );
                if done.is_ok() {
                    stage = 2;
                    self.signalled = value;
                }
            }
            if done.is_ok() {
                let acquire_back = [
                    barrier(
                        src_image,
                        src_range,
                        DECODE,
                        read_write,
                        DECODE,
                        read_write,
                        dpb_layout,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                    barrier(
                        dst_image,
                        dst_range,
                        DECODE,
                        WRITE,
                        DECODE,
                        WRITE,
                        dst_layout,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                ];
                done = self.run_copy_submit(
                    self.commands,
                    self.queue,
                    src_image,
                    dst_image,
                    &acquire_back,
                    &[],
                    &[],
                    None,
                );
                if done.is_ok() {
                    stage = 3;
                }
            }
            done
        };
        if result.is_err() && stage == 1 {
            // Best-effort: release both images back toward their pool layouts
            // on the copy queue, then acquire on the decode queue. Secondary
            // errors are ignored; the session is fatal either way.
            let release_back = [
                barrier(
                    src_image,
                    src_range,
                    COPY_STAGE,
                    TREAD,
                    DECODE,
                    read_write,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dpb_layout,
                    self.copy_family,
                    self.queue_family,
                ),
                barrier(
                    dst_image,
                    dst_range,
                    COPY_STAGE,
                    TWRITE,
                    DECODE,
                    WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_layout,
                    self.copy_family,
                    self.queue_family,
                ),
            ];
            if self
                .run_copy_submit(
                    self.copy_commands,
                    self.copy_queue,
                    src_image,
                    dst_image,
                    &release_back,
                    &[],
                    &[],
                    None,
                )
                .is_ok()
            {
                let acquire_back = [
                    barrier(
                        src_image,
                        src_range,
                        DECODE,
                        read_write,
                        DECODE,
                        read_write,
                        dpb_layout,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                    barrier(
                        dst_image,
                        dst_range,
                        DECODE,
                        WRITE,
                        DECODE,
                        WRITE,
                        dst_layout,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    ),
                ];
                let _ = self.run_copy_submit(
                    self.commands,
                    self.queue,
                    src_image,
                    dst_image,
                    &acquire_back,
                    &[],
                    &[],
                    None,
                );
            }
        } else if result.is_err() && stage == 2 {
            let acquire_back = [
                barrier(
                    src_image,
                    src_range,
                    DECODE,
                    read_write,
                    DECODE,
                    read_write,
                    dpb_layout,
                    dpb_layout,
                    self.copy_family,
                    self.queue_family,
                ),
                barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    DECODE,
                    WRITE,
                    dst_layout,
                    dst_layout,
                    self.copy_family,
                    self.queue_family,
                ),
            ];
            let _ = self.run_copy_submit(
                self.commands,
                self.queue,
                src_image,
                dst_image,
                &acquire_back,
                &[],
                &[],
                None,
            );
        }
        result
    }

    /// The 10-bit show-existing copy: materialises DPB slot `dpb` into
    /// pooled output `dst_image` through host staging and signals the
    /// session timeline at `value` from the upload submit. Each submit is
    /// fence-waited in place:
    ///
    /// 1. copy both DPB planes into a LINEAR same-format staging image
    ///    (the transfer-read bytes are the driver's packed stream — see
    ///    `show_existing_copy_gate` — so the staging holds packed rows at
    ///    its LINEAR pitch);
    /// 2. unpack each plane on the CPU to the format's expanded words
    ///    (`unpack_dpb_packed12_plane`);
    /// 3. upload the expanded planes tight into `dst_image`
    ///    (`vkCmdCopyBufferToImage`, `show_existing_upload_regions`).
    ///
    /// Both pool images rest in their decode layouts and are returned
    /// there, behind the same release/acquire family hand-off
    /// `copy_dpb_slot_to_output` runs when the copy family differs from
    /// the decode family. `self.signalled` advances the moment the
    /// signalling upload completes, so a later hand-off failure cannot
    /// re-signal the same timeline value. A failure after an image left
    /// its pool layout gets the same best-effort restore as the copy
    /// path; the caller treats any error here as fatal to the session.
    /// Show-existing pictures are rare (alt-ref re-presentations), so the
    /// staging round-trip and CPU unpack are an acceptable price for
    /// presenting the referenced frame correctly.
    fn copy_dpb_slot_to_output_unpacked(
        &mut self,
        dpb: usize,
        dst_image: vk::Image,
        value: u64,
    ) -> Result<()> {
        let (src_image, _) = self.dpb_image_and_layers(dpb);
        let (_, src_layer) = self.dpb_view_and_layer(dpb);
        let src_range = show_existing_src_range(src_layer);
        let dst_range = color_range();
        let copy_regions = show_existing_copy_regions(src_layer, self.coded);
        let half = vk::Extent2D {
            width: self.coded.width.div_ceil(2),
            height: self.coded.height.div_ceil(2),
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
        const DECODE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::VIDEO_DECODE_KHR;
        let read_write =
            vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        const WRITE: vk::AccessFlags2 = vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        const COPY_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COPY;
        const TREAD: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_READ;
        const TWRITE: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_WRITE;
        let dpb_layout = pool_initial_layout(true);
        let dst_layout = pool_initial_layout(false);
        let ignored = vk::QUEUE_FAMILY_IGNORED;
        // SAFETY: plain Vulkan calls on this session's handles; every
        // submit below is fence-waited in place, and the staging image /
        // upload buffer are destroyed here before their memory is freed.
        unsafe {
            // ---- LINEAR staging image (packed copy-out destination) ----
            let staging = self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(self.format)
                    .extent(vk::Extent3D {
                        width: self.coded.width,
                        height: self.coded.height,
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
            let cleanup_staging =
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
                cleanup_staging(&self.device, staging, None);
                return unsupported(
                    "no host-visible memory type for the show-existing unpack staging image",
                );
            };
            let staging_coherent = mem_props.memory_types[memory_type as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let staging_memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    cleanup_staging(&self.device, staging, None);
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(staging, staging_memory, 0) {
                cleanup_staging(&self.device, staging, Some(staging_memory));
                return Err(VkAv1DecodeError::Vulkan(e));
            }
            let staging_pre = barrier(
                staging,
                dst_range,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::empty(),
                COPY_STAGE,
                TWRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ignored,
                ignored,
            );
            // ---- copy-out: DPB planes -> staging (packed rows) ----
            // Hand-off progress mirrors `copy_dpb_slot_to_output`:
            // 0 = pool layout, 1 = released to the copy family,
            // 2 = copied and released back, 3 = acquired back (done).
            let mut stage = 0u8;
            let copied = if self.copy_family == self.queue_family {
                let pre = [
                    barrier(
                        src_image,
                        src_range,
                        DECODE,
                        read_write,
                        COPY_STAGE,
                        TREAD,
                        dpb_layout,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        ignored,
                        ignored,
                    ),
                    staging_pre,
                ];
                let post = [barrier(
                    src_image,
                    src_range,
                    COPY_STAGE,
                    TREAD,
                    DECODE,
                    read_write,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dpb_layout,
                    ignored,
                    ignored,
                )];
                let done = self.run_copy_submit(
                    self.copy_commands,
                    self.copy_queue,
                    src_image,
                    staging,
                    &pre,
                    &copy_regions,
                    &post,
                    None,
                );
                if done.is_ok() {
                    stage = 3;
                }
                done
            } else {
                let release = [barrier(
                    src_image,
                    src_range,
                    DECODE,
                    read_write,
                    COPY_STAGE,
                    TREAD,
                    dpb_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.queue_family,
                    self.copy_family,
                )];
                let mut done = self.run_copy_submit(
                    self.commands,
                    self.queue,
                    src_image,
                    staging,
                    &release,
                    &[],
                    &[],
                    None,
                );
                if done.is_ok() {
                    stage = 1;
                    let acquire = [
                        barrier(
                            src_image,
                            src_range,
                            COPY_STAGE,
                            TREAD,
                            COPY_STAGE,
                            TREAD,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            self.queue_family,
                            self.copy_family,
                        ),
                        staging_pre,
                    ];
                    let release_back = [barrier(
                        src_image,
                        src_range,
                        COPY_STAGE,
                        TREAD,
                        DECODE,
                        read_write,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    done = self.run_copy_submit(
                        self.copy_commands,
                        self.copy_queue,
                        src_image,
                        staging,
                        &acquire,
                        &copy_regions,
                        &release_back,
                        None,
                    );
                    if done.is_ok() {
                        stage = 2;
                    }
                }
                if done.is_ok() {
                    let acquire_back = [barrier(
                        src_image,
                        src_range,
                        DECODE,
                        read_write,
                        DECODE,
                        read_write,
                        dpb_layout,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    done = self.run_copy_submit(
                        self.commands,
                        self.queue,
                        src_image,
                        staging,
                        &acquire_back,
                        &[],
                        &[],
                        None,
                    );
                    if done.is_ok() {
                        stage = 3;
                    }
                }
                done
            };
            if copied.is_err() && stage == 1 {
                // Best-effort: release back toward the pool layout on the
                // copy queue, then acquire on the decode queue.
                let release_back = [barrier(
                    src_image,
                    src_range,
                    COPY_STAGE,
                    TREAD,
                    DECODE,
                    read_write,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dpb_layout,
                    self.copy_family,
                    self.queue_family,
                )];
                if self
                    .run_copy_submit(
                        self.copy_commands,
                        self.copy_queue,
                        src_image,
                        staging,
                        &release_back,
                        &[],
                        &[],
                        None,
                    )
                    .is_ok()
                {
                    let acquire_back = [barrier(
                        src_image,
                        src_range,
                        DECODE,
                        read_write,
                        DECODE,
                        read_write,
                        dpb_layout,
                        dpb_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    let _ = self.run_copy_submit(
                        self.commands,
                        self.queue,
                        src_image,
                        staging,
                        &acquire_back,
                        &[],
                        &[],
                        None,
                    );
                }
            } else if copied.is_err() && stage == 2 {
                let acquire_back = [barrier(
                    src_image,
                    src_range,
                    DECODE,
                    read_write,
                    DECODE,
                    read_write,
                    dpb_layout,
                    dpb_layout,
                    self.copy_family,
                    self.queue_family,
                )];
                let _ = self.run_copy_submit(
                    self.commands,
                    self.queue,
                    src_image,
                    staging,
                    &acquire_back,
                    &[],
                    &[],
                    None,
                );
            }
            if let Err(e) = copied {
                cleanup_staging(&self.device, staging, Some(staging_memory));
                return Err(e);
            }
            // ---- CPU unpack of the packed staging rows ----
            let layout0 = self.device.get_image_subresource_layout(
                staging,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            let layout1 = self.device.get_image_subresource_layout(
                staging,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            let expanded = (|| -> Result<(Vec<u8>, Vec<u8>)> {
                let mapped = self.device.map_memory(
                    staging_memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )?;
                let invalidated = if staging_coherent {
                    Ok(())
                } else {
                    self.device
                        .invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                            .memory(staging_memory)
                            .offset(0)
                            .size(requirements.size)])
                };
                // SAFETY: the staging allocation is requirements.size
                // bytes, host-visible, and the fenced copy-out made its
                // contents visible (invalidated above when the memory is
                // not coherent).
                let bytes =
                    std::slice::from_raw_parts(mapped.cast::<u8>(), requirements.size as usize);
                let plane0 = unpack_dpb_packed12_plane(
                    bytes,
                    layout0.row_pitch as usize,
                    self.coded.width as usize,
                    self.coded.height as usize,
                    1,
                );
                // Plane 0's packed rows may be followed by plane 1 at its
                // own LINEAR offset (get_image_subresource_layout); unpack
                // plane 1 from that offset at its own pitch. Its samples
                // are B/R component pairs per texel, in order.
                let plane1 = bytes
                    .get(layout1.offset as usize..)
                    .ok_or(VkAv1DecodeError::Overflow)
                    .and_then(|plane1_bytes| {
                        unpack_dpb_packed12_plane(
                            plane1_bytes,
                            layout1.row_pitch as usize,
                            half.width as usize,
                            half.height as usize,
                            2,
                        )
                    });
                self.device.unmap_memory(staging_memory);
                invalidated?;
                Ok((plane0?, plane1?))
            })();
            let (expanded0, expanded1) = match expanded {
                Ok(pair) => pair,
                Err(e) => {
                    cleanup_staging(&self.device, staging, Some(staging_memory));
                    return Err(e);
                }
            };
            cleanup_staging(&self.device, staging, Some(staging_memory));
            // ---- upload buffer (expanded planes tight) ----
            let upload_len = expanded0
                .len()
                .checked_add(expanded1.len())
                .ok_or(VkAv1DecodeError::Overflow)?;
            let buffer_size = u64::try_from(upload_len).map_err(|_| VkAv1DecodeError::Overflow)?;
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(buffer_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let cleanup_buffer =
                |device: &ash::Device, buffer: vk::Buffer, memory: Option<vk::DeviceMemory>| {
                    device.destroy_buffer(buffer, None);
                    if let Some(memory) = memory {
                        device.free_memory(memory, None);
                    }
                };
            let buffer_requirements = self.device.get_buffer_memory_requirements(buffer);
            let Some(buffer_memory_type) = find_memory_type(
                &mem_props,
                buffer_requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) else {
                cleanup_buffer(&self.device, buffer, None);
                return unsupported(
                    "no host-coherent memory type for the show-existing unpack \
                     upload buffer",
                );
            };
            let buffer_memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(buffer_requirements.size)
                    .memory_type_index(buffer_memory_type),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    cleanup_buffer(&self.device, buffer, None);
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, buffer_memory, 0) {
                cleanup_buffer(&self.device, buffer, Some(buffer_memory));
                return Err(VkAv1DecodeError::Vulkan(e));
            }
            let fill = (|| -> Result<()> {
                let mapped = self.device.map_memory(
                    buffer_memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )?;
                let base = mapped.cast::<u8>();
                // SAFETY: the buffer allocation is buffer_size bytes
                // (host-visible and coherent) and the two planes exactly
                // fill it.
                std::ptr::copy_nonoverlapping(expanded0.as_ptr(), base, expanded0.len());
                std::ptr::copy_nonoverlapping(
                    expanded1.as_ptr(),
                    base.add(expanded0.len()),
                    expanded1.len(),
                );
                self.device.unmap_memory(buffer_memory);
                Ok(())
            })();
            if let Err(e) = fill {
                cleanup_buffer(&self.device, buffer, Some(buffer_memory));
                return Err(e);
            }
            // ---- upload: buffer -> output planes, signal, restore ----
            let regions = show_existing_upload_regions(expanded0.len() as u64, self.coded);
            // Hand-off progress mirrors the copy-out above (dst side):
            // 0 = pool layout, 1 = released to the copy family,
            // 2 = uploaded and released back, 3 = acquired back (done).
            let mut ustage = 0u8;
            let result = if self.copy_family == self.queue_family {
                let pre = [barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    COPY_STAGE,
                    TWRITE,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ignored,
                    ignored,
                )];
                let post = [barrier(
                    dst_image,
                    dst_range,
                    COPY_STAGE,
                    TWRITE,
                    DECODE,
                    WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_layout,
                    ignored,
                    ignored,
                )];
                let done = self.run_buffer_submit(
                    self.copy_commands,
                    self.copy_queue,
                    buffer,
                    dst_image,
                    &pre,
                    &regions,
                    &post,
                    Some(value),
                );
                if done.is_ok() {
                    ustage = 3;
                    self.signalled = value;
                }
                done
            } else {
                let release = [barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    COPY_STAGE,
                    TWRITE,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    self.queue_family,
                    self.copy_family,
                )];
                let mut done = self.run_buffer_submit(
                    self.commands,
                    self.queue,
                    buffer,
                    dst_image,
                    &release,
                    &[],
                    &[],
                    None,
                );
                if done.is_ok() {
                    ustage = 1;
                    let acquire = [barrier(
                        dst_image,
                        dst_range,
                        COPY_STAGE,
                        TWRITE,
                        COPY_STAGE,
                        TWRITE,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        self.queue_family,
                        self.copy_family,
                    )];
                    let release_back = [barrier(
                        dst_image,
                        dst_range,
                        COPY_STAGE,
                        TWRITE,
                        DECODE,
                        WRITE,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    done = self.run_buffer_submit(
                        self.copy_commands,
                        self.copy_queue,
                        buffer,
                        dst_image,
                        &acquire,
                        &regions,
                        &release_back,
                        Some(value),
                    );
                    if done.is_ok() {
                        ustage = 2;
                        self.signalled = value;
                    }
                }
                if done.is_ok() {
                    let acquire_back = [barrier(
                        dst_image,
                        dst_range,
                        DECODE,
                        WRITE,
                        DECODE,
                        WRITE,
                        dst_layout,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    done = self.run_buffer_submit(
                        self.commands,
                        self.queue,
                        buffer,
                        dst_image,
                        &acquire_back,
                        &[],
                        &[],
                        None,
                    );
                    if done.is_ok() {
                        ustage = 3;
                    }
                }
                done
            };
            if result.is_err() && ustage == 1 {
                let release_back = [barrier(
                    dst_image,
                    dst_range,
                    COPY_STAGE,
                    TWRITE,
                    DECODE,
                    WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_layout,
                    self.copy_family,
                    self.queue_family,
                )];
                if self
                    .run_buffer_submit(
                        self.copy_commands,
                        self.copy_queue,
                        buffer,
                        dst_image,
                        &release_back,
                        &[],
                        &[],
                        None,
                    )
                    .is_ok()
                {
                    let acquire_back = [barrier(
                        dst_image,
                        dst_range,
                        DECODE,
                        WRITE,
                        DECODE,
                        WRITE,
                        dst_layout,
                        dst_layout,
                        self.copy_family,
                        self.queue_family,
                    )];
                    let _ = self.run_buffer_submit(
                        self.commands,
                        self.queue,
                        buffer,
                        dst_image,
                        &acquire_back,
                        &[],
                        &[],
                        None,
                    );
                }
            } else if result.is_err() && ustage == 2 {
                let acquire_back = [barrier(
                    dst_image,
                    dst_range,
                    DECODE,
                    WRITE,
                    DECODE,
                    WRITE,
                    dst_layout,
                    dst_layout,
                    self.copy_family,
                    self.queue_family,
                )];
                let _ = self.run_buffer_submit(
                    self.commands,
                    self.queue,
                    buffer,
                    dst_image,
                    &acquire_back,
                    &[],
                    &[],
                    None,
                );
            }
            cleanup_buffer(&self.device, buffer, Some(buffer_memory));
            result
        }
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
            .map_err(VkAv1DecodeError::from)?
        };
        Ok(())
    }

    /// Non-blocking health poll (submit entry): probes every outstanding ring
    /// fence and advances the confirmed count over the signalled prefix. A
    /// fence-status error (device loss included) is fatal here, at most one
    /// ring-depth of frames after it happened.
    fn poll_ring(&mut self) -> Result<u64> {
        let slots = self.tracker.outstanding_slots();
        if slots.is_empty() {
            return Ok(self.tracker.confirmed());
        }
        let mut statuses = Vec::with_capacity(slots.len());
        for slot in slots {
            // SAFETY: plain Vulkan call on this session's ring fence.
            statuses.push(
                unsafe { self.device.get_fence_status(self.ring[slot].fence) }
                    .map_err(VkAv1DecodeError::Vulkan)?,
            );
        }
        Ok(self.tracker.advance(&statuses))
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
                Err(vk::Result::TIMEOUT) => Err(VkAv1DecodeError::FenceTimeout),
                Err(e) => Err(VkAv1DecodeError::Vulkan(e)),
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

    /// Bounded-wait every outstanding ring fence, oldest first, confirming
    /// each as it signals. The verification readback and the show-existing
    /// copy run synchronously and drain first (see the H.264 session).
    fn drain_ring(&mut self) -> Result<()> {
        while let Some((_, slot)) = self.tracker.front() {
            self.wait_ring_fence(slot)?;
            self.tracker.advance(&[true]);
        }
        Ok(())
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
            self.device.reset_fences(&[self.fence])?;
            self.submit2(self.queue, &[submit], self.fence)?;
            self.wait_fence()?;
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

    /// Submits on `queue` of this session's device, taking the shared
    /// device's queue lock around the submit when there is one (see
    /// `vk_decode::Session::submit2`).
    ///
    /// # Safety
    /// `queue` and `fence` must belong to this session's device, and
    /// `submits` must be submittable on `queue`.
    unsafe fn submit2(
        &self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        // SAFETY: Caller guarantees `queue`/`fence` belong to `self.device`;
        // `queue_lock` is the lender's SDL mutex (recursive) or null for an
        // owned session.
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

    /// Waits for the submission fence (per-submit completion).
    fn wait_fence(&self) -> Result<()> {
        // SAFETY: plain Vulkan call on this session's fence.
        unsafe {
            match self
                .device
                .wait_for_fences(&[self.fence], true, WAIT.as_nanos() as u64)
            {
                Ok(()) => Ok(()),
                Err(vk::Result::TIMEOUT) => Err(VkAv1DecodeError::FenceTimeout),
                Err(e) => Err(VkAv1DecodeError::Vulkan(e)),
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
                Err(vk::Result::TIMEOUT) => Err(VkAv1DecodeError::Timeout),
                Err(e) => Err(VkAv1DecodeError::Vulkan(e)),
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
        // session): the copy must not race a decode still writing `image`.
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
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(staging, memory, 0) {
                cleanup(&self.device, staging, Some(memory));
                return Err(VkAv1DecodeError::Vulkan(e));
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
                device.reset_fences(&[self.fence])?;
                self.submit2(queue, &[submit], self.fence)?;
                self.wait_fence()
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
            // How far the layout/ownership hand-off got, so a mid-sequence
            // error can best-effort put the image back where the pool expects
            // it (`VIDEO_DECODE_DST_KHR`, decode-family owned — see
            // `pool_initial_layout`): `handed_to_copy` means a completed run
            // moved the image out of `VIDEO_DECODE_DST_KHR` to the copy side,
            // `handed_back` means the copy-queue release back to
            // `VIDEO_DECODE_DST_KHR` completed and only the decode-queue
            // acquire is outstanding. A run that fails before submitting
            // leaves the prior state intact, so restoring from the last
            // completed step is exact for those; a failure after submit (a
            // fence timeout) leaves whether its barrier executed ambiguous,
            // so the restore there is purely best-effort — secondary errors
            // are ignored and the original error propagates either way.
            let mut handed_to_copy = false;
            let mut handed_back = false;
            let result = if same_family {
                let barriers = [
                    barrier(
                        image,
                        plane0,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        ignored,
                        ignored,
                    ),
                    staging_barrier(
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ),
                ];
                match run(self.copy_commands, self.copy_queue, &barriers, Some(copy)) {
                    Ok(()) => {
                        handed_to_copy = true;
                        let barriers = [barrier(
                            image,
                            plane0,
                            vk::PipelineStageFlags2::COPY,
                            vk::AccessFlags2::TRANSFER_READ,
                            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                            ignored,
                            ignored,
                        )];
                        run(self.copy_commands, self.copy_queue, &barriers, None)
                    }
                    Err(e) => Err(e),
                }
            } else {
                // Release on the decode queue, acquire + copy + release on the copy queue,
                // acquire back on the decode queue; each submit fenced in between.
                let barriers = [barrier(
                    image,
                    plane0,
                    vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                    vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.queue_family,
                    self.copy_family,
                )];
                let mut result = run(self.commands, self.queue, &barriers, None);
                if result.is_ok() {
                    handed_to_copy = true;
                    let barriers = [
                        barrier(
                            image,
                            plane0,
                            vk::PipelineStageFlags2::COPY,
                            vk::AccessFlags2::TRANSFER_READ,
                            vk::PipelineStageFlags2::COPY,
                            vk::AccessFlags2::TRANSFER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            self.queue_family,
                            self.copy_family,
                        ),
                        staging_barrier(
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        ),
                    ];
                    result = run(self.copy_commands, self.copy_queue, &barriers, Some(copy));
                }
                if result.is_ok() {
                    let barriers = [barrier(
                        image,
                        plane0,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        self.copy_family,
                        self.queue_family,
                    )];
                    result = run(self.copy_commands, self.copy_queue, &barriers, None);
                    handed_back = result.is_ok();
                }
                if result.is_ok() {
                    let barriers = [barrier(
                        image,
                        plane0,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        self.copy_family,
                        self.queue_family,
                    )];
                    result = run(self.commands, self.queue, &barriers, None);
                }
                result
            };
            if result.is_err() {
                // Best-effort restore from the last completed step (see
                // above): mirror the hand-off in reverse, ignore secondary
                // errors, and let the original error propagate below.
                if same_family {
                    if handed_to_copy {
                        let barriers = [barrier(
                            image,
                            plane0,
                            vk::PipelineStageFlags2::COPY,
                            vk::AccessFlags2::TRANSFER_READ,
                            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                            ignored,
                            ignored,
                        )];
                        let _ = run(self.copy_commands, self.copy_queue, &barriers, None);
                    }
                } else if handed_back {
                    let barriers = [barrier(
                        image,
                        plane0,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        self.copy_family,
                        self.queue_family,
                    )];
                    let _ = run(self.commands, self.queue, &barriers, None);
                } else if handed_to_copy {
                    let barriers = [barrier(
                        image,
                        plane0,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                        vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                        self.copy_family,
                        self.queue_family,
                    )];
                    if run(self.copy_commands, self.copy_queue, &barriers, None).is_ok() {
                        let barriers = [barrier(
                            image,
                            plane0,
                            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                            vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                            vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                            self.copy_family,
                            self.queue_family,
                        )];
                        let _ = run(self.commands, self.queue, &barriers, None);
                    }
                }
            }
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
        // SAFETY: every handle below was made by this session and is freed
        // exactly once, in reverse creation order (the HEVC session's Drop,
        // adapted).
        let _ = self.wait_timeline(self.signalled);
        let _ = self.wait_fence();
        for slot in &self.ring {
            // SAFETY: plain Vulkan call on this session's ring fence.
            let _ = unsafe {
                self.device
                    .wait_for_fences(&[slot.fence], true, WAIT.as_nanos() as u64)
            };
        }
        unsafe {
            // Ring slots (see the H.264 session's Drop).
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
                    .free_command_buffers(self.copy_pool, &[self.copy_commands]);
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
    use crate::latency_bench::AV1_CLIP;
    use crate::native_decode::Av1Parser;

    fn clip_samples() -> Vec<Vec<u8>> {
        crate::mp4::read(AV1_CLIP).unwrap().samples
    }

    /// The 10-bit Profile 0 counterpart of the bundled bench clip: 1920x1080@60, 24
    /// frames, generated with libsvtav1 (`-pix_fmt yuv420p10le`; ffprobe reports
    /// `yuv420p10le` and SVT's main-profile 10-bit depth — the parser assertion below
    /// pins sequence profile 0 / bit depth 10). Kept under desktop-media's own fixtures
    /// so it never ships in the Android APK's bench assets the way `AV1_CLIP` does.
    const AV1_PROFILE0_10BIT_CLIP: &[u8] =
        include_bytes!("../../tests/fixtures/av1-profile0-10bit.mp4");

    fn clip10_samples() -> Vec<Vec<u8>> {
        crate::mp4::read(AV1_PROFILE0_10BIT_CLIP).unwrap().samples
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

    /// Whether a parsed AV1 picture is presented: a coded frame with
    /// `show_frame` set, or a `show_existing_frame` header re-presenting an
    /// earlier hidden frame. Hidden coded frames are decoded (they refresh
    /// reference slots the shown pictures use) but never presented, so the
    /// gates decode them and hash only shown pictures.
    fn picture_is_shown(info: &Av1PictureInfo) -> bool {
        info.frame.show_existing_frame || info.frame.show_frame
    }

    /// The gate hashes in display order: AV1 pictures decode in decode order
    /// (hidden frames first), while the FFmpeg reference emits shown pictures
    /// in display order — ascending `order_hint`, with a `show_existing_frame`
    /// picture carrying its shown frame's hint (the parser resolves it).
    /// Sorting the shown `(order_hint, hash)` pairs and taking the first
    /// `count` makes the sequences comparable; on an in-order clip (the 8-bit
    /// bench clip) the stable sort is a no-op.
    fn display_order_hashes(order_hint_hashes: &[(u32, String)], count: usize) -> Vec<String> {
        let mut sorted: Vec<(u32, String)> = order_hint_hashes.to_vec();
        sorted.sort_by_key(|(hint, _)| *hint);
        sorted
            .into_iter()
            .take(count)
            .map(|(_, hash)| hash)
            .collect()
    }

    #[test]
    fn display_order_hashes_sorts_shown_hints_and_skips_hidden_pictures() {
        let shown = |show_existing: bool, show_frame: bool, order_hint: u32| {
            let mut info = first_picture().1;
            info.frame.show_existing_frame = show_existing;
            info.frame.show_frame = show_frame;
            info.frame.order_hint = order_hint;
            info
        };
        // Hidden coded frame decodes but is not shown; the show-existing
        // header presenting it is shown at the same hint.
        assert!(!picture_is_shown(&shown(false, false, 2)));
        assert!(picture_is_shown(&shown(true, false, 2)));
        assert!(picture_is_shown(&shown(false, true, 0)));
        // Decode order 0, 4(hidden, skipped by the caller), 2(shown via
        // show-existing), 1, 3 sorts to display order by hint.
        let decode_order = vec![
            (0u32, "A".to_owned()),
            (2, "C".to_owned()),
            (1, "B".to_owned()),
            (3, "D".to_owned()),
        ];
        assert_eq!(
            display_order_hashes(&decode_order, 3),
            ["A", "B", "C"],
            "first shown pictures in order-hint (display) order"
        );
    }

    /// Regression (laptop 780M AV1-10 gate): the gate hashes of shown
    /// pictures #3 and #5 mismatched FFmpeg while #1/#2/#4 matched. The dump
    /// over this fixture (every picture of the first AUs: AU0 key hint 0;
    /// AU1 hints 16/8/4/2 hidden then 1 shown; AU2 a lone show-existing
    /// hint 2 via slot 6; AU3 hint 3 shown; AU4 a lone show-existing hint 4
    /// via slot 5) maps gate positions #1..#5 in display (order-hint) order
    /// to hints 0,1,2,3,4 — so #3 is AU2's show-existing presentation and
    /// #5 is AU4's, the only two show-existing pictures among the first
    /// five. This pure simulation drives the session mirror exactly as
    /// `decode_picture`/`decode_show_existing` do, through the same
    /// `plan_av1_setup` allocation authority the session submits (plan
    /// against the pre-refresh references, apply the refresh with the
    /// planned setup index after the submit for coded pictures — hidden
    /// ones included — resolve without mutating for show-existing) and
    /// tracks which hint's pixels each DPB image holds: every referenced
    /// slot must still name the image its tracked hint says it holds
    /// (allocation never overwrites a live reference, and the planned setup
    /// image never aliases one), every refreshed slot must name the planned
    /// setup image after the apply, and every show-existing resolution must
    /// land on the image holding the shown hint — pinned for the two gate
    /// failures (AU2 slot 6 -> DPB 4 holding hint 2, AU4 slot 5 -> DPB 3
    /// holding hint 4 at capacity 9), with the first AUs' planned setup
    /// indices pinned (hints 0,16,8,4,2,1,3 -> DPB 0,1,2,3,4,5,5) so any
    /// allocation-authority change breaks here first.
    #[test]
    fn av1_10bit_clip_mirror_resolves_show_existing_to_the_shown_hint() {
        let samples = clip10_samples();
        let mut parser = Av1Parser::new();
        let mut mirror = Av1SlotMirror::new(9);
        // Which picture's pixels each DPB image currently holds (the GPU
        // writes the reconstructed picture into the allocated setup image
        // at every coded submit; show-existing writes nothing).
        let mut content: [Option<u32>; 9] = [None; 9];
        let mut shown_hints: Vec<u32> = Vec::new();
        let mut resolutions: Vec<(usize, u32, usize)> = Vec::new();
        // (au_idx, pic_idx, hint, planned setup DPB) for every coded picture:
        // the allocation trace the session planner must reproduce.
        let mut plans: Vec<(usize, usize, u32, usize)> = Vec::new();
        for (au_idx, au) in samples.iter().enumerate() {
            let pictures = parser
                .parse_access_unit_multi(au)
                .unwrap_or_else(|e| panic!("AU {au_idx}: {e}"));
            for (pic_idx, info) in pictures.iter().enumerate() {
                let frame = &info.frame;
                if frame.show_existing_frame {
                    let dpb = mirror
                        .resolve_show_existing(frame)
                        .unwrap_or_else(|e| panic!("AU {au_idx} show-existing: {e}"));
                    assert_eq!(
                        mirror.order_hint_of(frame.frame_to_show_map_idx as usize),
                        Some(frame.order_hint),
                        "AU {au_idx}: slot {} still tracks the shown hint",
                        frame.frame_to_show_map_idx
                    );
                    assert_eq!(
                        content[dpb],
                        Some(frame.order_hint),
                        "AU {au_idx}: show-existing slot {} resolves to DPB {dpb}, \
                         which must hold hint {}",
                        frame.frame_to_show_map_idx,
                        frame.order_hint
                    );
                    resolutions.push((au_idx, frame.order_hint, dpb));
                } else {
                    // References resolve against the pre-refresh mirror, and
                    // allocation must never have overwritten a live one.
                    for slot in frame.ref_frame_indices {
                        if let Some(dpb) = mirror.dpb_of(slot as usize) {
                            assert_eq!(
                                content[dpb],
                                mirror.order_hint_of(slot as usize),
                                "AU {au_idx} hint {}: reference slot {slot} names DPB {dpb} \
                                 holding a picture other than its tracked hint",
                                frame.order_hint
                            );
                        }
                    }
                    let plan = plan_av1_setup(&mirror, frame)
                        .unwrap_or_else(|e| panic!("AU {au_idx} hint {}: {e}", frame.order_hint));
                    assert!(
                        !plan.ref_dpbs.contains(&plan.setup_dpb),
                        "AU {au_idx} pic {pic_idx} hint {}: planned setup DPB {} \
                         aliases a live reference {:?}",
                        frame.order_hint,
                        plan.setup_dpb,
                        plan.ref_dpbs
                    );
                    mirror.apply_refresh(frame, plan.setup_dpb);
                    // Allocation authority: every slot this picture refreshes
                    // now names the planned (submitted) setup image.
                    for slot in 0..8 {
                        if (frame.refresh_frame_flags >> slot) & 1 == 1 {
                            assert_eq!(
                                mirror.dpb_of(slot),
                                Some(plan.setup_dpb),
                                "AU {au_idx} pic {pic_idx} hint {}: refreshed slot {slot} \
                                 must name the planned setup DPB {}",
                                frame.order_hint,
                                plan.setup_dpb
                            );
                        }
                    }
                    content[plan.setup_dpb] = Some(frame.order_hint);
                    plans.push((au_idx, pic_idx, frame.order_hint, plan.setup_dpb));
                }
                if picture_is_shown(info) {
                    shown_hints.push(frame.order_hint);
                }
            }
        }
        // The two gate failures, pinned: AU2 (gate #3) and AU4 (gate #5).
        assert!(
            resolutions.contains(&(2, 2, 4)),
            "AU2 show-existing hint 2 resolves slot 6 to DPB 4: {resolutions:?}"
        );
        assert!(
            resolutions.contains(&(4, 4, 3)),
            "AU4 show-existing hint 4 resolves slot 5 to DPB 3: {resolutions:?}"
        );
        // Allocation-authority pin: the planned setup DPB for the first coded
        // pictures (AU0 key, AU1's hidden chain + shown hint 1, AU3 hint 3).
        // Hint 1 and hint 3 refresh nothing, so both take the one unheld
        // image (5) as transient reconstruction storage.
        let first_plans: Vec<(usize, usize, u32, usize)> = plans.iter().take(7).copied().collect();
        assert_eq!(
            first_plans,
            [
                (0, 0, 0, 0),
                (1, 0, 16, 1),
                (1, 1, 8, 2),
                (1, 2, 4, 3),
                (1, 3, 2, 4),
                (1, 4, 1, 5),
                (3, 0, 3, 5),
            ],
            "planned setup DPBs for the first coded pictures: {plans:?}"
        );
        // Gate ordering pin: shown hints in display order are 0..5 first.
        let mut display = shown_hints.clone();
        display.sort_unstable();
        assert_eq!(
            &display[..5],
            &[0, 1, 2, 3, 4],
            "first shown hints in display order"
        );
    }

    /// The show-existing copy records one layer-scoped barrier range and
    /// one copy region per plane (FFmpeg's layered copy-out shape), not a
    /// whole-image `REMAINING_ARRAY_LAYERS` transition with a single
    /// COLOR-aspect region — the form the laptop AV1-10 gate hashed wrong
    /// at exactly the show-existing pictures.
    #[test]
    fn show_existing_copy_is_per_layer_and_per_plane() {
        let range = show_existing_src_range(4);
        assert_eq!(range.base_array_layer, 4);
        assert_eq!(range.layer_count, 1);
        assert!(range.aspect_mask == vk::ImageAspectFlags::COLOR);
        let regions = show_existing_copy_regions(
            4,
            vk::Extent2D {
                width: 1920,
                height: 1088,
            },
        );
        assert!(regions[0].src_subresource.aspect_mask == vk::ImageAspectFlags::PLANE_0);
        assert_eq!(regions[0].src_subresource.base_array_layer, 4);
        assert_eq!(regions[0].src_subresource.layer_count, 1);
        assert!(regions[0].dst_subresource.aspect_mask == vk::ImageAspectFlags::PLANE_0);
        assert_eq!(regions[0].dst_subresource.base_array_layer, 0);
        assert_eq!(
            (regions[0].extent.width, regions[0].extent.height),
            (1920, 1088),
            "plane 0 copies the coded extent"
        );
        assert!(regions[1].src_subresource.aspect_mask == vk::ImageAspectFlags::PLANE_1);
        assert_eq!(regions[1].src_subresource.base_array_layer, 4);
        assert_eq!(
            (regions[1].extent.width, regions[1].extent.height),
            (960, 544),
            "plane 1 copies the 4:2:0 half extent"
        );
        // Odd coded extents round the chroma extent up, never down.
        let odd = show_existing_copy_regions(
            0,
            vk::Extent2D {
                width: 1919,
                height: 1079,
            },
        );
        assert_eq!((odd[1].extent.width, odd[1].extent.height), (960, 540));
    }

    /// DPB pool images must never be created disjoint: they are bound with
    /// one whole-image memory, and a disjoint create flag in the probed
    /// supported-flags mask makes transfer copies out of the DPB read
    /// different bytes than the hardware decoder wrote (laptop AV1-10
    /// probe). The flags take the output pool's shape instead.
    #[test]
    fn dpb_create_flags_strip_disjoint_and_match_output_shape() {
        let bare = dpb_create_flags_for(vk::ImageCreateFlags::empty());
        assert!(bare.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(bare.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
        assert!(!bare.contains(vk::ImageCreateFlags::DISJOINT));

        let probed = dpb_create_flags_for(
            vk::ImageCreateFlags::DISJOINT | vk::ImageCreateFlags::CUBE_COMPATIBLE,
        );
        assert!(
            !probed.contains(vk::ImageCreateFlags::DISJOINT),
            "DISJOINT is stripped even when the driver lists it as supported"
        );
        assert!(
            probed.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE),
            "other probed bits survive"
        );
        assert!(probed.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(probed.contains(vk::ImageCreateFlags::EXTENDED_USAGE));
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

    /// The Profile 0 fixture is what the 10-bit gates claim it is (sequence profile 0,
    /// bit depth 10, 1080p60 shape) and the software reference path decodes it to
    /// 10-bit pictures — the frames
    /// `vk_decode_av1_profile0_10bit_clip_luma10_matches_ffmpeg` hashes against. A host
    /// without the software decoder reports that instead of passing.
    #[test]
    fn av1_profile0_10bit_clip_is_profile0_and_decodes_in_software() {
        let clip = crate::mp4::read(AV1_PROFILE0_10BIT_CLIP).expect("Profile 0 clip parses as mp4");
        assert_eq!(clip.codec, crate::mp4::Codec::Av1);
        assert_eq!((clip.width, clip.height, clip.fps), (1920, 1080, 60));
        assert_eq!(clip.samples.len(), 24);
        let mut parser = Av1Parser::new();
        let first = parser
            .parse_access_unit(&clip.samples[0])
            .expect("first AU parses");
        assert_eq!(first.params.seq_profile, 0, "Profile 0");
        assert_eq!(first.params.bit_depth, 10, "10-bit");
        match ffmpeg_luma10_hashes(
            &clip.samples,
            5,
            u32::from(clip.width),
            u32::from(clip.height),
        ) {
            Some(hashes) => assert_eq!(hashes.len(), 5),
            None => eprintln!(
                "av1_profile0_10bit_clip_is_profile0_and_decodes_in_software: no 10-bit \
                 software reference available here (the GPU gate reports the same)"
            ),
        }
    }

    fn first_picture() -> (Vec<u8>, Av1PictureInfo) {
        let samples = clip_samples();
        let au = samples[0].clone();
        let mut parser = Av1Parser::new();
        let info = parser.parse_access_unit(&au).unwrap();
        (au, info)
    }

    /// Parses AUs 0..=index in order and returns AU `index`'s info (slot
    /// snapshots are sequential, as a live parser would see them).
    fn picture_at(index: usize) -> (Vec<u8>, Av1PictureInfo) {
        let samples = clip_samples();
        let mut parser = Av1Parser::new();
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
    fn setup_reference_info_mirrors_the_refresh_entry() {
        let (_au, info) = first_picture();
        let frame = &info.frame;
        let reference = build_setup_reference_info(frame);
        assert_eq!(
            reference.RefFrameSignBias,
            sign_bias_mask(frame),
            "the setup slot carries the current frame's whole mask"
        );
        assert_eq!(reference.OrderHint, frame.order_hint as u8);
        assert_eq!(reference.SavedOrderHints, order_hints_u8(frame));
        assert_eq!(
            reference.flags.disable_frame_end_update_cdf(),
            u32::from(frame.disable_frame_end_update_cdf)
        );
        assert_eq!(
            reference.flags.segmentation_enabled(),
            u32::from(frame.segmentation.segmentation_enabled)
        );
        // The same values `apply_refresh` stores for this picture once the driver
        // holds it in the setup slot (the clip's key frame refreshes every slot).
        let mut mirror = Av1SlotMirror::new(4);
        mirror.apply_refresh(frame, 2);
        let entry = mirror.entry(0).expect("key frame refreshes slot 0");
        assert_eq!(reference.frame_type, entry.frame_type);
        assert_eq!(reference.OrderHint, entry.order_hint as u8);
        assert_eq!(reference.SavedOrderHints, entry.saved_order_hints);
        assert_eq!(
            reference.flags.disable_frame_end_update_cdf(),
            u32::from(entry.disable_frame_end_update_cdf)
        );
        assert_eq!(
            reference.flags.segmentation_enabled(),
            u32::from(entry.segmentation_enabled)
        );
    }

    #[test]
    fn sign_bias_masks_pass_whole_to_active_and_setup_infos() {
        let (_au, info) = first_picture();
        let mut frame = info.frame.clone();
        // GOLDEN | ALTREF | BWDREF (reference names 1, 2, 3): a multi-bit mask.
        frame.ref_frame_sign_bias = [false, true, true, true, false, false, false, false];
        let mask = sign_bias_mask(&frame);
        assert_eq!(mask, 0b0000_1110);
        let mut mirror = Av1SlotMirror::new(4);
        mirror.apply_refresh(&frame, 2);
        let entry = mirror.entry(2).expect("the picture refreshed slot 2");
        assert_eq!(entry.ref_frame_sign_bias_mask, mask);
        // The driver-facing active-reference field is the whole stored mask,
        // not a single extracted bit - even though a later frame's own
        // biases differ entirely.
        assert_eq!(build_reference_info(entry).RefFrameSignBias, mask);
        let mut later = info.frame.clone();
        later.ref_frame_sign_bias = [true, false, false, false, false, false, false, false];
        // The setup slot carries the current (later) frame's whole mask.
        assert_eq!(
            build_setup_reference_info(&later).RefFrameSignBias,
            0b0000_0001
        );
        assert_eq!(build_setup_reference_info(&frame).RefFrameSignBias, mask);
    }

    #[test]
    fn active_limit_refuses_below_av1s_distinct_reference_need() {
        // Needed DPB is the fixed 8 slots; AV1 names at most 7 distinct
        // references, so the effective active limit must reach 7.
        assert_eq!(MAX_DISTINCT_REFERENCES, 7);
        assert!(
            av1_active_limit(6, 64, NUM_REF_SLOTS).is_err(),
            "maxActiveReferencePictures below 7 refuses at open"
        );
        assert!(
            av1_active_limit(16, 4, NUM_REF_SLOTS).is_err(),
            "a slot cap below the need also refuses (effective active < 7)"
        );
        assert_eq!(av1_active_limit(7, 64, NUM_REF_SLOTS).unwrap(), 7);
        assert_eq!(av1_active_limit(16, 64, NUM_REF_SLOTS).unwrap(), 8);
        // Per-picture enforcement against the stored limit.
        assert!(distinct_refs_over_limit(8, 7));
        assert!(!distinct_refs_over_limit(7, 7));
        assert!(!distinct_refs_over_limit(0, 7));
    }

    #[test]
    fn session_extent_rounds_up_to_granularity_and_checks_the_probed_range() {
        let extent = |width: u32, height: u32| vk::Extent2D { width, height };
        // The clip's sequence maximum is 1920x1080: at a 16x16 access
        // granularity the session extent rounds UP to 1920x1088 (the HEVC
        // clip's coded height), never staying at the unaligned maximum.
        let rounded = av1_session_extent(
            extent(1920, 1080),
            extent(16, 16),
            extent(4096, 2160),
            extent(16, 16),
        )
        .expect("fits the probed range");
        assert_eq!(
            (rounded.width, rounded.height),
            (1920, 1088),
            "rounded UP per dimension to the access granularity"
        );
        assert!(
            av1_session_extent(
                extent(1920, 1080),
                extent(16, 16),
                extent(4096, 1087),
                extent(16, 16),
            )
            .is_none(),
            "rounded-up height past max refuses the device"
        );
        assert!(
            av1_session_extent(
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
                av1_session_extent(extent(100, 100), extent(1, 1), extent(4096, 4096), extent(0, 0)),
                Some(found) if found.width == 100 && found.height == 100
            ),
            "zero granularity behaves as no rounding"
        );
    }

    #[test]
    fn loop_filter_update_deltas_stay_zero() {
        let (_au, mut info) = first_picture();
        info.frame.loop_filter.loop_filter_delta_enabled = true;
        info.frame.loop_filter.loop_filter_delta_update = true;
        let owned = OwnedStdAv1Picture::build(&info).unwrap();
        assert_eq!(owned.loop_filter.flags.loop_filter_delta_enabled(), 1);
        assert_eq!(owned.loop_filter.flags.loop_filter_delta_update(), 1);
        assert_eq!(
            owned.loop_filter.update_ref_delta, 0,
            "update_ref_delta is distinct AV1 syntax the parser does not carry"
        );
        assert_eq!(owned.loop_filter.update_mode_delta, 0);
    }

    #[test]
    fn std_params_mirror_the_clip_sequence_header() {
        let (_au, info) = first_picture();
        let params = &info.params;
        let owned = OwnedStdAv1Params::build(params).unwrap();
        eprintln!(
            "vk_decode_av1 clip params: profile={} level={} max={}x{} bit_depth={} \
             order_hint_bits={} timing={} film_grain={}",
            params.seq_profile,
            params.operating_points[0].seq_level_idx,
            params.max_frame_width,
            params.max_frame_height,
            params.bit_depth,
            params.order_hint_bits,
            params.timing_info_present_flag,
            params.film_grain_params_present,
        );
        assert_eq!(
            owned.seq.seq_profile,
            vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN
        );
        assert_eq!(owned.seq.max_frame_width_minus_1, 1919);
        assert_eq!(owned.seq.max_frame_height_minus_1, 1079);
        assert_eq!(
            owned.seq.frame_width_bits_minus_1,
            params.frame_width_bits_minus_1
        );
        assert_eq!(
            owned.seq.order_hint_bits_minus_1, 6,
            "7 order-hint bits in the clip"
        );
        assert_eq!(owned.color_config.BitDepth, 8);
        assert_eq!(owned.color_config.subsampling_x, 1, "4:2:0");
        assert_eq!(owned.color_config.subsampling_y, 1, "4:2:0");
        assert_eq!(
            owned.color_config.color_primaries,
            u32::from(params.color_primaries)
        );
        assert_eq!(
            owned.seq.pTimingInfo.is_null(),
            params.timing_info.is_none(),
            "timing pointer follows the mirrored data"
        );
        assert!(!owned.seq.pColorConfig.is_null(), "color config fixed up");
    }

    #[test]
    fn std_picture_mirrors_the_clip_frame_header() {
        let (_au, info) = first_picture();
        let owned = OwnedStdAv1Picture::build(&info).unwrap();
        let frame = &info.frame;
        eprintln!(
            "vk_decode_av1 AU0 std pic: type={} order_hint={} refresh={:#x} primary={} \
             tiles={}x{} base_q={} apply_grain={} update_grain={} seg_enabled={} \
             film_ptr_null={}",
            owned.picture.frame_type,
            owned.picture.OrderHint,
            owned.picture.refresh_frame_flags,
            owned.picture.primary_ref_frame,
            owned.tile_info.TileCols,
            owned.tile_info.TileRows,
            owned.quantization.base_q_idx,
            frame.film_grain.apply_grain,
            frame.film_grain.update_grain,
            frame.segmentation.segmentation_enabled,
            owned.picture.pFilmGrain.is_null(),
        );
        assert_eq!(
            owned.picture.frame_type,
            vk::native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
        );
        assert_eq!(owned.picture.OrderHint, frame.order_hint as u8);
        assert_eq!(
            owned.picture.refresh_frame_flags, 0xFF,
            "key frame refreshes all"
        );
        assert_eq!(owned.picture.primary_ref_frame, 7, "PRIMARY_REF_NONE");
        assert_eq!(owned.picture.OrderHints, order_hints_u8(frame));
        assert_eq!(
            owned.picture.expectedFrameId, [0; 8],
            "no frame ids in the clip"
        );
        assert_eq!(owned.tile_info.TileCols, 1);
        assert_eq!(owned.tile_info.TileRows, 1);
        assert_eq!(owned.mi_col_starts.len(), 2, "cols + sentinel");
        assert_eq!(owned.mi_row_starts.len(), 2, "rows + sentinel");
        assert!(
            !owned.tile_info.pMiColStarts.is_null(),
            "tile arrays fixed up"
        );
        assert_eq!(
            owned.quantization.base_q_idx,
            u8::try_from(frame.base_q_idx).unwrap()
        );
        assert_eq!(
            owned.loop_filter.loop_filter_level,
            frame.loop_filter.loop_filter_level
        );
        assert_eq!(
            owned.segmentation.FeatureData,
            frame.segmentation.feature_data
        );
        assert_eq!(
            owned.picture.pFilmGrain.is_null(),
            !(frame.film_grain.apply_grain || frame.film_grain.update_grain),
            "film grain pointer follows apply/update"
        );
        assert!(!owned.picture.pTileInfo.is_null());
        assert!(!owned.picture.pQuantization.is_null());
        assert!(!owned.picture.pSegmentation.is_null());
        assert!(!owned.picture.pLoopFilter.is_null());
        assert!(!owned.picture.pGlobalMotion.is_null());
    }

    #[test]
    fn tile_packing_addresses_tile_data_in_the_packed_buffer() {
        let (au, info) = first_picture();
        let mut packed = Vec::new();
        let result = pack_av1_bitstream(&au, &info, &mut packed).unwrap();
        assert_eq!(result.frame_header_offset, 0, "header OBU packed first");
        assert_eq!(
            packed.len(),
            info.frame.header_obu_range.end - info.frame.header_obu_range.start,
            "frame-OBU form packs the whole OBU once"
        );
        assert_eq!(result.tile_offsets.len(), 1, "clip AU0 is one tile");
        let tile = &info.tile_groups[0].tiles[0];
        let expect_offset = (tile.range.start - info.frame.header_obu_range.start) as u32;
        assert_eq!(result.tile_offsets[0], expect_offset);
        assert_eq!(
            result.tile_sizes[0] as usize,
            tile.range.end - tile.range.start
        );
        let at = result.tile_offsets[0] as usize;
        let size = result.tile_sizes[0] as usize;
        assert_eq!(
            &packed[at..at + size],
            &au[tile.range.clone()],
            "packed bytes are the Phase-1 tile range verbatim"
        );
        // AU1 (inter) packs the same way.
        let (au1, info1) = picture_at(1);
        let mut packed1 = Vec::new();
        let result1 = pack_av1_bitstream(&au1, &info1, &mut packed1).unwrap();
        assert_eq!(result1.tile_offsets.len(), 1);
        let tile1 = &info1.tile_groups[0].tiles[0];
        let at1 = result1.tile_offsets[0] as usize;
        assert_eq!(
            &packed1[at1..at1 + result1.tile_sizes[0] as usize],
            &au1[tile1.range.clone()]
        );
    }

    #[test]
    fn slot_mirror_refresh_and_resolution_follow_the_parser_snapshots() {
        let (_au0, key) = first_picture();
        let (_au1, mut inter) = picture_at(1);
        let mut mirror = Av1SlotMirror::new(8);

        // Keyframe: nothing resolves yet; refresh-all allocates one image and
        // every slot names it with hint 0.
        assert_eq!(mirror.resolve_ref_names(&key.frame), [-1; 7]);
        let dpb0 = mirror
            .allocate(&key.frame, &[])
            .expect("keyframe refreshes");
        mirror.apply_refresh(&key.frame, dpb0);
        for slot in 0..8 {
            assert_eq!(mirror.dpb_of(slot), Some(dpb0), "slot {slot}");
            assert_eq!(mirror.order_hint_of(slot), Some(0), "slot {slot}");
        }
        assert_eq!(mirror.resolve_ref_names(&key.frame), [dpb0 as i32; 7]);

        // Inter (clip AU1): every name resolves to the keyframe image; the
        // clip refreshes a subset â€” tweak to refresh slot 0 only and check
        // only that slot moves, with the pre-refresh snapshot saved.
        inter.frame.refresh_frame_flags = 0b1;
        inter.frame.order_hint = 1;
        assert_eq!(mirror.reference_dpbs(&inter.frame), vec![dpb0]);
        let dpb1 = mirror
            .allocate(&inter.frame, &mirror.reference_dpbs(&inter.frame))
            .expect("slot-0 refresh allocates");
        assert_ne!(
            dpb1, dpb0,
            "a free image is preferred over a referenced one"
        );
        let saved_before = order_hints_u8(&inter.frame);
        mirror.apply_refresh(&inter.frame, dpb1);
        assert_eq!(mirror.dpb_of(0), Some(dpb1));
        assert_eq!(mirror.order_hint_of(0), Some(1));
        for slot in 1..8 {
            assert_eq!(mirror.dpb_of(slot), Some(dpb0), "slot {slot} untouched");
        }
        let entry = mirror.entry(0).expect("slot 0 tracked");
        assert_eq!(entry.frame_type, frame_type_raw(Av1FrameType::InterFrame));
        assert_eq!(entry.saved_order_hints, saved_before);
        assert_eq!(
            entry.segmentation_enabled,
            inter.frame.segmentation.segmentation_enabled
        );
    }

    #[test]
    fn slot_mirror_allocation_reuses_refreshed_only_then_exhausts() {
        let (_au0, key) = first_picture();
        let (_au1, mut inter) = picture_at(1);
        // One-image pool: after the keyframe every slot holds the only image.
        // An inter picture referencing it (as all names do) and refreshing
        // slot 0 cannot allocate: the setup slot may not alias a reference.
        let mut mirror = Av1SlotMirror::new(1);
        let dpb0 = mirror.allocate(&key.frame, &[]).unwrap();
        mirror.apply_refresh(&key.frame, dpb0);
        inter.frame.refresh_frame_flags = 0b1;
        let refs = mirror.reference_dpbs(&inter.frame);
        assert_eq!(refs, vec![dpb0]);
        assert_eq!(
            mirror.allocate(&inter.frame, &refs),
            Err(VkAv1DecodeError::DpbExhausted)
        );
        // Refreshing nothing still needs a reconstructed-picture image, so a pool
        // whose only image every slot names has none to give...
        inter.frame.refresh_frame_flags = 0;
        assert_eq!(
            mirror.allocate(&inter.frame, &refs),
            Err(VkAv1DecodeError::DpbExhausted)
        );
        // ...while a pool with one more image than slots always has one (the
        // session sizes it that way): the unnamed image is taken.
        let mut mirror = Av1SlotMirror::new(2);
        let dpb0 = mirror.allocate(&key.frame, &[]).unwrap();
        mirror.apply_refresh(&key.frame, dpb0);
        inter.frame.refresh_frame_flags = 0;
        assert_eq!(
            mirror.allocate(&inter.frame, &refs),
            Ok(1),
            "a non-refreshing picture takes the unnamed transient image"
        );
        mirror.apply_refresh(&inter.frame, 1);
        assert_eq!(mirror.dpb_of(0), Some(dpb0), "no slot refreshed");
        // A refreshing picture reuses the refreshed-only image when no image is
        // free: slot 0 -> dpb1 refreshed, everything else -> dpb0, then a
        // picture refreshing only slot 0's holders can take dpb1 only if it
        // is not a current reference â€” with names pointing at slot 1 (dpb0)
        // dpb1 is refreshed-only and is reused.
        inter.frame.refresh_frame_flags = 0b1;
        let dpb1 = mirror
            .allocate(&inter.frame, &mirror.reference_dpbs(&inter.frame))
            .unwrap();
        mirror.apply_refresh(&inter.frame, dpb1);
        // Names now resolve via slot 1 (dpb0) for LAST if we point it there.
        inter.frame.ref_frame_indices = [1; 7];
        let refs = mirror.reference_dpbs(&inter.frame);
        assert_eq!(refs, vec![dpb0]);
        let reused = mirror.allocate(&inter.frame, &refs).unwrap();
        assert_eq!(reused, dpb1, "refreshed-only image is reused");
    }

    #[test]
    fn show_existing_resolution_names_the_shown_slot_and_never_mutates() {
        let (_au0, key) = first_picture();
        let (_au1, mut inter) = picture_at(1);
        let mut mirror = Av1SlotMirror::new(9);
        // Nothing refreshed yet: any show-existing slot is a visible miss.
        let mut show_existing = inter.clone();
        show_existing.frame.show_existing_frame = true;
        show_existing.frame.frame_to_show_map_idx = 0;
        assert!(matches!(
            mirror.resolve_show_existing(&show_existing.frame),
            Err(VkAv1DecodeError::MissingReference)
        ));
        // Keyframe refreshes every slot into one image; an inter refreshing
        // slot 0 only moves that slot (the clip-shape from the mirror test).
        let dpb0 = mirror.allocate(&key.frame, &[]).unwrap();
        mirror.apply_refresh(&key.frame, dpb0);
        inter.frame.refresh_frame_flags = 0b1;
        inter.frame.order_hint = 1;
        let dpb1 = mirror
            .allocate(&inter.frame, &mirror.reference_dpbs(&inter.frame))
            .unwrap();
        mirror.apply_refresh(&inter.frame, dpb1);
        let snapshot: Vec<(Option<usize>, Option<u32>)> = (0..8)
            .map(|slot| (mirror.dpb_of(slot), mirror.order_hint_of(slot)))
            .collect();
        // Slot 0 shows the inter image, every other slot still the keyframe.
        assert_eq!(
            mirror.resolve_show_existing(&show_existing.frame),
            Ok(dpb1),
            "frame_to_show_map_idx names the refreshed slot's image"
        );
        show_existing.frame.frame_to_show_map_idx = 3;
        assert_eq!(
            mirror.resolve_show_existing(&show_existing.frame),
            Ok(dpb0),
            "an unrefreshed-by-inter slot still names the keyframe image"
        );
        // Out-of-range slot indices miss visibly too.
        show_existing.frame.frame_to_show_map_idx = 8;
        assert!(matches!(
            mirror.resolve_show_existing(&show_existing.frame),
            Err(VkAv1DecodeError::MissingReference)
        ));
        // Resolution is read-only: mirror state is exactly as before.
        let after: Vec<(Option<usize>, Option<u32>)> = (0..8)
            .map(|slot| (mirror.dpb_of(slot), mirror.order_hint_of(slot)))
            .collect();
        assert_eq!(after, snapshot, "show-existing resolution never mutates");
    }

    #[test]
    fn show_existing_copy_gate_names_the_exact_missing_piece() {
        let fmt = vk::Format::G8_B8R8_2PLANE_420_UNORM;
        let other = vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        assert!(
            show_existing_copy_gate(fmt, fmt, true, true).is_ok(),
            "matching 8-bit formats with both transfer usages copy"
        );
        assert!(matches!(
            show_existing_copy_gate(fmt, other, true, true),
            Err(VkAv1DecodeError::Unsupported(why)) if why.contains("format")
        ));
        assert!(matches!(
            show_existing_copy_gate(fmt, fmt, false, true),
            Err(VkAv1DecodeError::Unsupported(why)) if why.contains("TRANSFER_SRC")
        ));
        assert!(matches!(
            show_existing_copy_gate(fmt, fmt, true, false),
            Err(VkAv1DecodeError::Unsupported(why)) if why.contains("TRANSFER_DST")
        ));
        // 10-bit: the staging-unpack route needs only the transfer usages
        // (copy-out reads the DPB through TRANSFER_SRC, the upload writes
        // through TRANSFER_DST) — no blit features, which the AMD driver
        // does not advertise for this format at all.
        assert!(
            show_existing_copy_gate(other, other, true, true).is_ok(),
            "matching 10-bit formats with both transfer usages unpack through staging"
        );
        assert!(matches!(
            show_existing_copy_gate(other, other, false, true),
            Err(VkAv1DecodeError::Unsupported(why)) if why.contains("TRANSFER_SRC")
        ));
        assert!(matches!(
            show_existing_copy_gate(other, other, true, false),
            Err(VkAv1DecodeError::Unsupported(why)) if why.contains("TRANSFER_DST")
        ));
    }

    /// LSB-first 12-bit-field writer for the production-unpack fixtures:
    /// the exact inverse of `unpack_dpb_packed12_plane` per row (fields
    /// are the sample codes themselves, below 1024).
    fn pack_packed12_row(samples: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        for &sample in samples {
            acc |= u32::from(sample & 0xFFF) << bits;
            bits += 12;
            while bits >= 8 {
                out.push((acc & 0xFF) as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push((acc & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn dpb_packed12_unpack_recovers_the_laptop_fixture_and_expands() {
        // The laptop row-0 fixture `41 10 04 41 04`: masked 12-bit fields
        // decode to the lease's first samples 65, 65, 65 (LSB-first
        // 10-bit packing of the same bytes gives [65, 260, 16, 17]).
        let expanded = unpack_dpb_packed12_plane(&[0x41, 0x10, 0x04, 0x41, 0x04], 5, 3, 1, 1)
            .expect("fixture row unpacks");
        let expected: Vec<u8> = [65u16, 65, 65]
            .iter()
            .flat_map(|code| (code << 6).to_le_bytes())
            .collect();
        assert_eq!(expanded, expected);

        // Synthetic round-trip with pitch padding between rows (garbage
        // in the padding must not leak into the samples), plane 0 shape.
        let (width, height) = (4usize, 2usize);
        let samples: Vec<u16> = vec![0, 1, 65, 1023, 512, 300, 42, 777];
        let pitch = 8usize; // packed row is 6 bytes; 2 bytes of padding
        let mut packed = Vec::new();
        for row in samples.chunks_exact(width) {
            let mut p = pack_packed12_row(row);
            p.resize(pitch, 0xEE);
            packed.extend_from_slice(&p);
        }
        let expanded = unpack_dpb_packed12_plane(&packed, pitch, width, height, 1)
            .expect("padded rows unpack");
        let expected: Vec<u8> = samples
            .iter()
            .flat_map(|code| (code << 6).to_le_bytes())
            .collect();
        assert_eq!(expanded, expected);

        // Plane 1 shape: two components (B, R) per texel, interleaved in
        // the packed row in texel order.
        let texels: Vec<(u16, u16)> = vec![(10, 900), (1023, 0), (511, 512)];
        let row_samples: Vec<u16> = texels.iter().flat_map(|(b, r)| [*b, *r]).collect();
        let packed1 = pack_packed12_row(&row_samples);
        let expanded1 = unpack_dpb_packed12_plane(&packed1, packed1.len(), texels.len(), 1, 2)
            .expect("plane 1 row unpacks");
        let expected1: Vec<u8> = row_samples
            .iter()
            .flat_map(|code| (code << 6).to_le_bytes())
            .collect();
        assert_eq!(expanded1, expected1);

        // A staging slice too short for the claimed rows refuses visibly
        // instead of zero-padding samples into existence.
        assert_eq!(
            unpack_dpb_packed12_plane(&packed, pitch, width, height + 1, 1),
            Err(VkAv1DecodeError::Overflow)
        );
        assert_eq!(packed12_row_bytes(4), 6);
        assert_eq!(packed12_row_bytes(3), 5);
    }

    #[test]
    fn show_existing_upload_regions_are_tight_per_plane() {
        let coded = vk::Extent2D {
            width: 1920,
            height: 1088,
        };
        let plane0_len = 1920u64 * 1088 * 2;
        let regions = show_existing_upload_regions(plane0_len, coded);
        assert!(regions[0].image_subresource.aspect_mask == vk::ImageAspectFlags::PLANE_0);
        assert_eq!(regions[0].buffer_offset, 0);
        assert_eq!(
            (
                regions[0].image_extent.width,
                regions[0].image_extent.height
            ),
            (1920, 1088),
            "plane 0 uploads the coded extent tight"
        );
        assert!(regions[1].image_subresource.aspect_mask == vk::ImageAspectFlags::PLANE_1);
        assert_eq!(regions[1].buffer_offset, plane0_len);
        assert_eq!(
            (
                regions[1].image_extent.width,
                regions[1].image_extent.height
            ),
            (960, 544),
            "plane 1 uploads the 4:2:0 half extent tight"
        );
        let odd = show_existing_upload_regions(
            0,
            vk::Extent2D {
                width: 1919,
                height: 1079,
            },
        );
        assert_eq!(
            (odd[1].image_extent.width, odd[1].image_extent.height),
            (960, 540),
            "odd coded extents round the chroma extent up, never down"
        );
    }

    /// LSB-first packed-10 writer for the probe-identification fixtures:
    /// the exact inverse of `unpack_lsb_packed10`.
    fn pack_lsb_packed10(samples: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        for &sample in samples {
            acc |= u32::from(sample & 0x3FF) << bits;
            bits += 10;
            while bits >= 8 {
                out.push((acc & 0xFF) as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push((acc & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn packed10_unpack_recovers_lsb_first_samples() {
        // The laptop row-0 pattern: 41 10 04 41 04 unpacks to
        // [65, 260, 16, 17] (65 is the lease's first expanded sample).
        assert_eq!(
            unpack_lsb_packed10(&[0x41, 0x10, 0x04, 0x41, 0x04], 4),
            [65, 260, 16, 17]
        );
        let samples: Vec<u16> = (0..37u16).map(|i| (i * 53 + 7) & 0x3FF).collect();
        assert_eq!(
            unpack_lsb_packed10(&pack_lsb_packed10(&samples), samples.len()),
            samples
        );
    }

    #[test]
    fn packed10_match_report_identifies_the_layout() {
        // Per-row packed: each extracted row carries width packed samples
        // in its first bytes, zero padding to the expanded row size.
        let (width, height) = (8usize, 2usize);
        let row_bytes = width * 2;
        let lease_samples: Vec<u16> = (1..=(width * height) as u16)
            .map(|i| (i * 37) & 0x3FF)
            .collect();
        let lease: Vec<u8> = lease_samples
            .iter()
            .flat_map(|s| (s << 6).to_le_bytes())
            .collect();
        let mut dpb = Vec::new();
        for row in lease_samples.chunks_exact(width) {
            let mut packed = pack_lsb_packed10(row);
            packed.resize(row_bytes, 0);
            dpb.extend_from_slice(&packed);
        }
        let m = probe_packed10_matches(&dpb, row_bytes, &lease, row_bytes).expect("shapes match");
        assert_eq!(m.per_row, m.total, "per-row packed unpacks onto the lease");
        assert!(
            m.continuous < m.total,
            "row padding breaks the continuous stream"
        );

        // Interleaved packed: one continuous stream — luma row, luma row,
        // then a chroma row of width B/R-pair samples — padded to the
        // extracted plane size.
        let (width, height) = (4usize, 2usize);
        let row_bytes = width * 2;
        let lease_samples: Vec<u16> = (1..=(width * height) as u16)
            .map(|i| (i * 91) & 0x3FF)
            .collect();
        let lease: Vec<u8> = lease_samples
            .iter()
            .flat_map(|s| (s << 6).to_le_bytes())
            .collect();
        let mut stream: Vec<u16> = lease_samples.clone();
        stream.extend((0..width as u16).map(|i| 500 + i));
        let mut dpb = pack_lsb_packed10(&stream);
        dpb.resize(height * row_bytes, 0);
        let m = probe_packed10_matches(&dpb, row_bytes, &lease, row_bytes).expect("shapes match");
        assert_eq!(
            m.interleaved, m.total,
            "interleaved packed unpacks onto the lease"
        );
        assert!(m.best() == m.total);
    }

    #[test]
    fn refusals_name_the_unmirrored_or_unrepresentable_field() {
        let (_au, info) = first_picture();

        // 10-bit sequences open (the probed profile carries the depth, so the
        // format pick requires the 10-bit two-plane format); 12-bit and
        // frame-id sequences refuse at open, naming the reason.
        let mut ten_bit = info.params.clone();
        ten_bit.bit_depth = 10;
        assert!(open_params(&ten_bit).is_ok(), "10-bit 4:2:0 opens");
        let (profile10, _, _) = video_profile_av1(&ten_bit).unwrap();
        assert!(
            profile10.luma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_10
                && profile10.chroma_bit_depth == vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );
        let mut twelve_bit = info.params.clone();
        twelve_bit.bit_depth = 12;
        assert!(matches!(
            open_params(&twelve_bit),
            Err(VkAv1DecodeError::BadParams(why)) if why.contains("12-bit")
        ));
        assert!(
            video_profile_av1(&twelve_bit).is_err(),
            "12-bit has no profile depth here"
        );
        let mut frame_ids = info.params.clone();
        frame_ids.frame_id_numbers_present_flag = true;
        assert!(matches!(
            open_params(&frame_ids),
            Err(VkAv1DecodeError::BadParams(why)) if why.contains("expectedFrameId")
        ));

        // Timing flag/data mismatch refuses at params build.
        let mut timing = info.params.clone();
        timing.timing_info_present_flag = true;
        timing.timing_info = None;
        assert!(matches!(
            OwnedStdAv1Params::build(&timing),
            Err(VkAv1DecodeError::BadParams(why)) if why.contains("timing_info")
        ));

        // Show-existing pictures refuse at the decode-submit gate (they never
        // reach it: `decode_picture` routes them to the copy bypass first).
        let mut show_existing = info.clone();
        show_existing.frame.show_existing_frame = true;
        assert!(matches!(
            check_picture_submittable(&show_existing, 1 << 20),
            Err(VkAv1DecodeError::BadParams(why)) if why.contains("show_existing_frame")
        ));

        // Film-grain point counts beyond the std arrays refuse (only when
        // the grain is actually linked, i.e. applied/updated).
        let mut grain = info.clone();
        grain.frame.film_grain.apply_grain = true;
        grain.frame.film_grain.num_y_points = 15;
        assert!(matches!(
            OwnedStdAv1Picture::build(&grain),
            Err(VkAv1DecodeError::BadParams(why)) if why.contains("film grain")
        ));
    }

    /// The Phase 2 gate: decode the clip's first 30 access units natively
    /// and compare the luma hash of the first complete pictures against the
    /// software FFmpeg path (`media::VideoDecoder` with no hardware,
    /// `Codec::Av1`). A device without video decode reports its caps and
    /// returns â€” that is a probe result, not a pass. NEVER RUN HERE: this
    /// host is banned from Vulkan decode execution.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_av1; \
                run with --ignored --nocapture on a suitable host (never the banned one)"]
    fn vk_decode_av1_clip_luma_matches_ffmpeg() {
        use sha2::{Digest, Sha256};
        let samples = clip_samples();
        let mut parser = Av1Parser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        eprintln!(
            "vk_decode_av1 gate: profile={} level={} max={}x{} bit_depth={}",
            params.seq_profile,
            params.operating_points[0].seq_level_idx,
            params.max_frame_width,
            params.max_frame_height,
            params.bit_depth,
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode_av1 gate: UNSUPPORTED here: {error}");
                return;
            }
        };
        eprintln!(
            "vk_decode_av1 gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        // Access units may carry several pictures (hidden frames plus a
        // show-existing header): decode each in order, hash only shown
        // pictures, then compare in display (order-hint) order.
        let mut vk_hint_hashes: Vec<(u32, String)> = Vec::new();
        let mut parser = Av1Parser::new();
        for (index, au) in samples.iter().take(30).enumerate() {
            let pictures = parser
                .parse_access_unit_multi(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            for info in &pictures {
                let decoded = session
                    .decode_picture(au, info)
                    .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"));
                if picture_is_shown(info) {
                    let plane = session
                        .copy_plane0_to_host(decoded.output_image)
                        .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
                    assert_eq!(
                        plane.len(),
                        (params.max_frame_width * params.max_frame_height) as usize
                            * plane0_bytes_per_sample(session.output_format),
                        "tight display luma rows (2 bytes/sample at 10-bit)"
                    );
                    vk_hint_hashes.push((
                        info.frame.order_hint,
                        format!("{:x}", Sha256::digest(&plane)),
                    ));
                }
            }
        }
        eprintln!(
            "vk_decode_av1 gate: shown order hints in decode order (first 8): {:?}",
            vk_hint_hashes
                .iter()
                .take(8)
                .map(|(hint, _)| *hint)
                .collect::<Vec<_>>()
        );
        let vk_hashes = display_order_hashes(&vk_hint_hashes, HASHED);
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed (decode order): {vk_hint_hashes:?}"
        );
        match ffmpeg_luma_hashes(
            &samples,
            HASHED,
            params.max_frame_width,
            params.max_frame_height,
        ) {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode_av1 gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode_av1 gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(vk_hashes, ffmpeg_hashes, "luma must match FFmpeg exactly");
            }
            None => {
                eprintln!(
                    "vk_decode_av1 gate: no FFmpeg luma reference available here; \
                     native hashes (stability across runs not compared): {vk_hashes:?}"
                );
            }
        }
    }

    /// The 10-bit Profile 0 gate: the 8-bit gate above with the Profile 0 fixture. The
    /// session must open the 10-bit two-plane output (asserted, never an 8-bit
    /// fall-through), and both sides hash true 10-bit luma codes — the Vulkan copy's
    /// high-bits words reduced by `vk10_luma_code_bytes`, the software plane by
    /// `ffmpeg_luma10_hashes` — so the compare is exact, not a downconvert or a
    /// non-zero check. A device without video decode reports its caps and returns.
    /// NEVER RUN HERE: this host is banned from Vulkan decode execution.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_av1 \
                (10-bit 4:2:0); run with --ignored --nocapture on a suitable host \
                (never the banned one)"]
    fn vk_decode_av1_profile0_10bit_clip_luma10_matches_ffmpeg() {
        use sha2::{Digest, Sha256};
        let samples = clip10_samples();
        let mut parser = Av1Parser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        assert_eq!(params.seq_profile, 0, "Profile 0 fixture");
        assert_eq!(params.bit_depth, 10, "10-bit fixture");
        eprintln!(
            "vk_decode_av1 Profile0-10 gate: profile={} level={} max={}x{} bit_depth={}",
            params.seq_profile,
            params.operating_points[0].seq_level_idx,
            params.max_frame_width,
            params.max_frame_height,
            params.bit_depth,
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode_av1 Profile0-10 gate: UNSUPPORTED here: {error}");
                return;
            }
        };
        assert_eq!(
            session.output_format.as_raw(),
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16.as_raw(),
            "a Profile 0 10-bit session opens the 10-bit two-plane output, never 8-bit"
        );
        eprintln!(
            "vk_decode_av1 Profile0-10 gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        // SVT-AV1 packs several coded pictures (hidden frames) and
        // show-existing headers into single access units: decode every
        // picture in order, hash only shown pictures (coded `show_frame`
        // frames and show-existing presentations), then compare against
        // FFmpeg's display-order output by ascending order hint.
        let mut vk_hint_hashes: Vec<(u32, String)> = Vec::new();
        let mut parser = Av1Parser::new();
        for (index, au) in samples.iter().take(30).enumerate() {
            let pictures = parser
                .parse_access_unit_multi(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            eprintln!(
                "vk_decode_av1 Profile0-10 gate: AU {index} carries {} picture(s)",
                pictures.len()
            );
            for info in &pictures {
                let decoded = session
                    .decode_picture(au, info)
                    .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"));
                if picture_is_shown(info) {
                    let plane = session
                        .copy_plane0_to_host(decoded.output_image)
                        .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
                    assert_eq!(
                        plane.len(),
                        (params.max_frame_width * params.max_frame_height) as usize * 2,
                        "tight display luma rows, 2 bytes/sample at 10-bit"
                    );
                    vk_hint_hashes.push((
                        info.frame.order_hint,
                        format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&plane))),
                    ));
                }
                // A hidden picture's lease drops here: its output slot
                // returns to the pool unused (it stays in the DPB).
            }
        }
        eprintln!(
            "vk_decode_av1 Profile0-10 gate: shown order hints in decode order \
             (first 8): {:?} ({} shown hashed)",
            vk_hint_hashes
                .iter()
                .take(8)
                .map(|(hint, _)| *hint)
                .collect::<Vec<_>>(),
            vk_hint_hashes.len()
        );
        let vk_hashes = display_order_hashes(&vk_hint_hashes, HASHED);
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed (decode order): {vk_hint_hashes:?}"
        );
        match ffmpeg_luma10_hashes(
            &samples,
            HASHED,
            params.max_frame_width,
            params.max_frame_height,
        ) {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode_av1 Profile0-10 gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode_av1 Profile0-10 gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(
                    vk_hashes, ffmpeg_hashes,
                    "10-bit luma must match FFmpeg exactly"
                );
            }
            None => {
                eprintln!(
                    "vk_decode_av1 Profile0-10 gate: no FFmpeg 10-bit luma reference \
                     available here; native hashes (stability across runs not compared): \
                     {vk_hashes:?}"
                );
            }
        }
    }

    /// DIAGNOSTIC (temporary probe, kept ignored with its test below): shared
    /// core of the probe's host copies. Copies `src_aspect` of `src_image`
    /// (one layer at `src_layer`, resting in `src_layout` with `src_access`)
    /// into LINEAR staging of `staging_format` and extracts tight display
    /// rows exactly like the gate (`vk10_luma_code_bytes` hashes downstream).
    /// Adaptation of `copy_plane0_to_host`: the caller names the source's
    /// resting role (DPB `VIDEO_DECODE_DPB_KHR`/READ|WRITE vs output pool's
    /// `VIDEO_DECODE_DST_KHR`/WRITE) so the range/access and restore barriers
    /// match it. Submits reuse the session's fenced `run_copy_submit` on the
    /// copy queue with the same release/acquire hand-off
    /// `copy_dpb_slot_to_output` runs when the copy family differs. With
    /// `whole_image` the source aspect is COLOR into same-format staging and
    /// the extraction is plane 0 of that staging read at its LINEAR pitch
    /// (packed bytes, full pitch rows, bounded by the allocation) instead of
    /// display-cropped R16 rows. Returns the plane plus the staging
    /// `(offset, pitch, row_bytes)` actually used for extraction.
    /// `staging_extent`/`copy_extent` name the staging image and copy sizes
    /// (coded plane 0 by default at the call sites; the coded/display half
    /// extents for plane-1 reads), `dst_aspect` the copy's destination
    /// aspect, and `extract_aspect`/`extract_rows`/`extract_row_bytes` the
    /// extraction shape (`extract_row_bytes` only in display-cropped mode).
    #[allow(clippy::too_many_arguments)]
    fn probe_plane0_to_host_from(
        session: &mut Session,
        src_image: vk::Image,
        src_layer: u32,
        src_layout: vk::ImageLayout,
        src_access: vk::AccessFlags2,
        src_aspect: vk::ImageAspectFlags,
        staging_format: vk::Format,
        whole_image: bool,
        staging_extent: vk::Extent2D,
        copy_extent: vk::Extent2D,
        dst_aspect: vk::ImageAspectFlags,
        extract_aspect: vk::ImageAspectFlags,
        extract_rows: usize,
        extract_row_bytes: usize,
    ) -> Result<(Vec<u8>, u64, u64, usize)> {
        session.drain_ring()?;
        // SAFETY: plain Vulkan calls on this session's device; every submit
        // is fenced via `run_copy_submit`, staging is destroyed here.
        unsafe {
            let staging = session.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(staging_format)
                    .extent(vk::Extent3D {
                        width: staging_extent.width,
                        height: staging_extent.height,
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
            let cleanup =
                |device: &ash::Device, staging: vk::Image, memory: Option<vk::DeviceMemory>| {
                    device.destroy_image(staging, None);
                    if let Some(memory) = memory {
                        device.free_memory(memory, None);
                    }
                };
            let requirements = session.device.get_image_memory_requirements(staging);
            let mem_props = session
                .instance
                .get_physical_device_memory_properties(session.physical_device);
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
                cleanup(&session.device, staging, None);
                return unsupported("probe: no host-visible memory type for staging");
            };
            let memory = match session.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    cleanup(&session.device, staging, None);
                    return Err(VkAv1DecodeError::Vulkan(e));
                }
            };
            if let Err(e) = session.device.bind_image_memory(staging, memory, 0) {
                cleanup(&session.device, staging, Some(memory));
                return Err(VkAv1DecodeError::Vulkan(e));
            }
            let plane0_range = vk::ImageSubresourceRange {
                aspect_mask: src_aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: src_layer,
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
            const DECODE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::VIDEO_DECODE_KHR;
            // The resting decode access of the source (READ|WRITE for a DPB
            // slot, WRITE for an output-pool image); every barrier below
            // names it through this one variable.
            let read_write = src_access;
            const COPY_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COPY;
            const TREAD: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_READ;
            const TWRITE: vk::AccessFlags2 = vk::AccessFlags2::TRANSFER_WRITE;
            // The source's resting layout, restored by the post barriers.
            let dpb_layout = src_layout;
            let ignored = vk::QUEUE_FAMILY_IGNORED;
            let copy = vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: src_aspect,
                    mip_level: 0,
                    base_array_layer: src_layer,
                    layer_count: 1,
                },
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: dst_aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                extent: vk::Extent3D {
                    width: copy_extent.width,
                    height: copy_extent.height,
                    depth: 1,
                },
            };
            let staging_pre = barrier(
                staging,
                color_range(),
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::empty(),
                COPY_STAGE,
                TWRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ignored,
                ignored,
            );
            let result = if session.copy_family == session.queue_family {
                let pre = [
                    barrier(
                        src_image,
                        plane0_range,
                        DECODE,
                        read_write,
                        COPY_STAGE,
                        TREAD,
                        dpb_layout,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        ignored,
                        ignored,
                    ),
                    staging_pre,
                ];
                let post = [barrier(
                    src_image,
                    plane0_range,
                    COPY_STAGE,
                    TREAD,
                    DECODE,
                    read_write,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dpb_layout,
                    ignored,
                    ignored,
                )];
                session.run_copy_submit(
                    session.copy_commands,
                    session.copy_queue,
                    src_image,
                    staging,
                    &pre,
                    &[copy],
                    &post,
                    None,
                )
            } else {
                let release = [barrier(
                    src_image,
                    plane0_range,
                    DECODE,
                    read_write,
                    COPY_STAGE,
                    TREAD,
                    dpb_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    session.queue_family,
                    session.copy_family,
                )];
                let mut done = session.run_copy_submit(
                    session.commands,
                    session.queue,
                    src_image,
                    staging,
                    &release,
                    &[],
                    &[],
                    None,
                );
                if done.is_ok() {
                    let acquire = [
                        barrier(
                            src_image,
                            plane0_range,
                            COPY_STAGE,
                            TREAD,
                            COPY_STAGE,
                            TREAD,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            session.queue_family,
                            session.copy_family,
                        ),
                        staging_pre,
                    ];
                    let release_back = [barrier(
                        src_image,
                        plane0_range,
                        COPY_STAGE,
                        TREAD,
                        DECODE,
                        read_write,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dpb_layout,
                        session.copy_family,
                        session.queue_family,
                    )];
                    done = session.run_copy_submit(
                        session.copy_commands,
                        session.copy_queue,
                        src_image,
                        staging,
                        &acquire,
                        &[copy],
                        &release_back,
                        None,
                    );
                }
                if done.is_ok() {
                    let acquire_back = [barrier(
                        src_image,
                        plane0_range,
                        DECODE,
                        read_write,
                        DECODE,
                        read_write,
                        dpb_layout,
                        dpb_layout,
                        session.copy_family,
                        session.queue_family,
                    )];
                    done = session.run_copy_submit(
                        session.commands,
                        session.queue,
                        src_image,
                        staging,
                        &acquire_back,
                        &[],
                        &[],
                        None,
                    );
                }
                done
            };
            if let Err(e) = result {
                cleanup(&session.device, staging, Some(memory));
                return Err(e);
            }
            // Extraction shape: the per-plane read keeps the gate's
            // display-cropped rows off the COLOR layout of the R16 staging;
            // the whole-image read takes plane 0 of the same-format LINEAR
            // staging at its own (LINEAR-valid) PLANE_0 layout, full pitch
            // rows bounded by the allocation so a surprising pitch cannot
            // read out of bounds.
            let (layout, rows, row_bytes) = if whole_image {
                let layout = session.device.get_image_subresource_layout(
                    staging,
                    vk::ImageSubresource {
                        aspect_mask: extract_aspect,
                        mip_level: 0,
                        array_layer: 0,
                    },
                );
                let pitch = layout.row_pitch as usize;
                let available = (requirements.size as usize).saturating_sub(layout.offset as usize);
                let rows = available
                    .checked_div(pitch)
                    .map_or(0, |by_pitch| extract_rows.min(by_pitch));
                (layout, rows, pitch)
            } else {
                let layout = session.device.get_image_subresource_layout(
                    staging,
                    vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        array_layer: 0,
                    },
                );
                (layout, extract_rows, extract_row_bytes)
            };
            let (staging_offset, staging_pitch) = (layout.offset, layout.row_pitch);
            let mapped = session.device.map_memory(
                memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )?;
            let base = mapped.cast::<u8>();
            let mut plane = Vec::with_capacity(row_bytes * rows);
            for y in 0..rows {
                let start = staging_offset as usize + y * staging_pitch as usize;
                // SAFETY: staging is host-visible/coherent and the fence in
                // `run_copy_submit` made the copy visible (as in
                // `copy_plane0_to_host`); whole-image rows are bounded by
                // the allocation check above.
                let row = std::slice::from_raw_parts(base.add(start), row_bytes);
                plane.extend_from_slice(row);
            }
            session.device.unmap_memory(memory);
            cleanup(&session.device, staging, Some(memory));
            Ok((plane, staging_offset, staging_pitch, row_bytes))
        }
    }

    /// DPB-direct plane-0 read of slot `dpb` (the probe's original check):
    /// the source rests in `VIDEO_DECODE_DPB_KHR` with READ|WRITE decode
    /// access, at the layer the production copy derives
    /// (`dpb_view_and_layer`). Returns plane + `(src_image, src_layer,
    /// images-vec-index, staging_offset, staging_pitch, row_bytes)`.
    type ProbeDpbPlaneRead = (Vec<u8>, vk::Image, u32, usize, u64, u64, usize);

    fn probe_plane0_from_dpb_to_host(
        session: &mut Session,
        dpb: usize,
    ) -> Result<ProbeDpbPlaneRead> {
        let (src_image, _) = session.dpb_image_and_layers(dpb);
        let (_, src_layer) = session.dpb_view_and_layer(dpb);
        let vec_idx = if session.is_layered() { 0 } else { dpb };
        let read_write =
            vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        let coded = session.coded;
        let (plane, offset, pitch, row_bytes) = probe_plane0_to_host_from(
            session,
            src_image,
            src_layer,
            pool_initial_layout(true),
            read_write,
            vk::ImageAspectFlags::PLANE_0,
            plane0_staging_format(session.output_format),
            false,
            coded,
            coded,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::PLANE_0,
            session.display.1 as usize,
            session.display.0 as usize * plane0_bytes_per_sample(session.output_format),
        )?;
        Ok((
            plane, src_image, src_layer, vec_idx, offset, pitch, row_bytes,
        ))
    }

    /// Output-image plane-0 read with the same extraction-core shape as the
    /// DPB-direct read, so the byte diagnostics compare like with like: the
    /// source rests in `VIDEO_DECODE_DST_KHR` with WRITE decode access, at
    /// layer 0. Returns `(plane, staging_offset, staging_pitch, row_bytes)`.
    fn probe_plane0_from_output_to_host(
        session: &mut Session,
        image: vk::Image,
    ) -> Result<(Vec<u8>, u64, u64, usize)> {
        let coded = session.coded;
        probe_plane0_to_host_from(
            session,
            image,
            0,
            pool_initial_layout(false),
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
            vk::ImageAspectFlags::PLANE_0,
            plane0_staging_format(session.output_format),
            false,
            coded,
            coded,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::PLANE_0,
            session.display.1 as usize,
            session.display.0 as usize * plane0_bytes_per_sample(session.output_format),
        )
    }

    /// DPB-direct plane-1 read of slot `dpb` (the packed-stream
    /// counterpart of `probe_plane0_from_dpb_to_host`): same-format LINEAR
    /// staging, PLANE_1 aspect copy at the coded half extent into the
    /// staging's PLANE_1, read back at that plane's LINEAR pitch rows.
    /// Returns `(plane, staging_offset, staging_pitch, row_bytes)` with
    /// `row_bytes` the full pitch. Diagnostic only.
    fn probe_plane1_from_dpb_to_host(
        session: &mut Session,
        dpb: usize,
    ) -> Result<(Vec<u8>, u64, u64, usize)> {
        let (src_image, _) = session.dpb_image_and_layers(dpb);
        let (_, src_layer) = session.dpb_view_and_layer(dpb);
        let read_write =
            vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        let half = vk::Extent2D {
            width: session.coded.width.div_ceil(2),
            height: session.coded.height.div_ceil(2),
        };
        probe_plane0_to_host_from(
            session,
            src_image,
            src_layer,
            pool_initial_layout(true),
            read_write,
            vk::ImageAspectFlags::PLANE_1,
            session.format,
            true,
            session.coded,
            half,
            vk::ImageAspectFlags::PLANE_1,
            vk::ImageAspectFlags::PLANE_1,
            half.height as usize,
            0,
        )
    }

    /// Output-image plane-1 read (the lease counterpart): PLANE_1 of the
    /// output copy into `R16G16` LINEAR staging at the display chroma
    /// extent, display-cropped tight rows (B/R words interleaved).
    /// Diagnostic only.
    fn probe_plane1_from_output_to_host(
        session: &mut Session,
        image: vk::Image,
    ) -> Result<(Vec<u8>, u64, u64, usize)> {
        let chroma = vk::Extent2D {
            width: session.display.0.div_ceil(2),
            height: session.display.1.div_ceil(2),
        };
        probe_plane0_to_host_from(
            session,
            image,
            0,
            pool_initial_layout(false),
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
            vk::ImageAspectFlags::PLANE_1,
            vk::Format::R16G16_UNORM,
            false,
            chroma,
            chroma,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::PLANE_1,
            chroma.height as usize,
            chroma.width as usize * 4,
        )
    }

    /// ONE alternative read of DPB slot `dpb`: a whole-image single
    /// COLOR-aspect copy (no per-plane split) into same-format LINEAR
    /// staging, plane 0 then read back at the staging's packed LINEAR
    /// layout. If this agrees with the lease/FFmpeg while the per-plane
    /// read does not, the per-plane copy regions are the bug; if it
    /// disagrees the same way, the DPB image's own memory layout is the
    /// suspect. Returns `(packed_plane0, staging_offset, staging_pitch,
    /// row_bytes)` where `row_bytes` is the full staging pitch.
    fn probe_whole_color_from_dpb_to_host(
        session: &mut Session,
        dpb: usize,
    ) -> Result<(Vec<u8>, u64, u64, usize)> {
        let (src_image, _) = session.dpb_image_and_layers(dpb);
        let (_, src_layer) = session.dpb_view_and_layer(dpb);
        let read_write =
            vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR;
        probe_plane0_to_host_from(
            session,
            src_image,
            src_layer,
            pool_initial_layout(true),
            read_write,
            vk::ImageAspectFlags::COLOR,
            session.format,
            true,
            session.coded,
            session.coded,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::PLANE_0,
            session.coded.height as usize,
            0,
        )
    }

    /// Lowercase hex of the first `max` bytes, space-separated (probe dumps).
    fn probe_hex_prefix(bytes: &[u8], max: usize) -> String {
        bytes
            .iter()
            .take(max)
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Hex of the first `max` bytes of plane row `row` (tight rows of
    /// `row_bytes`), or `<oob>` past the end. Diagnostic only.
    fn probe_row_prefix(plane: &[u8], row_bytes: usize, row: usize, max: usize) -> String {
        if row_bytes == 0 {
            return "<no-rows>".to_owned();
        }
        plane
            .chunks_exact(row_bytes)
            .nth(row)
            .map_or_else(|| "<oob>".to_owned(), |r| probe_hex_prefix(r, max))
    }

    /// Per-row SHA-256 match summary between two tight planes: how many rows
    /// hash identically, and the first mismatching row index. Diagnostic only.
    fn probe_row_match_summary(a: &[u8], b: &[u8], row_bytes: usize) -> String {
        use sha2::{Digest, Sha256};
        if row_bytes == 0 {
            return "rows=0 (row_bytes=0)".to_owned();
        }
        let mut matches = 0usize;
        let mut first_mismatch: Option<usize> = None;
        let mut rows = 0usize;
        for (y, (ra, rb)) in a
            .chunks_exact(row_bytes)
            .zip(b.chunks_exact(row_bytes))
            .enumerate()
        {
            rows += 1;
            if Sha256::digest(ra) == Sha256::digest(rb) {
                matches += 1;
            } else if first_mismatch.is_none() {
                first_mismatch = Some(y);
            }
        }
        format!(
            "rows={rows} match={matches} mismatch={} first_mismatch={first_mismatch:?} \
             a_len={} b_len={}",
            rows - matches,
            a.len(),
            b.len()
        )
    }

    /// Per-row SHA-256 digests of the reduced 10-bit code bytes of a tight
    /// Vulkan plane row set (the representation FFmpeg row hashes use).
    fn probe_reduced_row_hashes(plane: &[u8], row_bytes: usize) -> Vec<String> {
        use sha2::{Digest, Sha256};
        if row_bytes == 0 {
            return Vec::new();
        }
        plane
            .chunks_exact(row_bytes)
            .map(|r| format!("{:x}", Sha256::digest(vk10_luma_code_bytes(r))))
            .collect()
    }

    /// Match count + first mismatch between two per-row digest lists.
    fn probe_row_hash_compare(label: &str, mine: &[String], ffmpeg: &[String]) -> String {
        let rows = mine.len().min(ffmpeg.len());
        let matches = mine[..rows]
            .iter()
            .zip(&ffmpeg[..rows])
            .filter(|(x, y)| x == y)
            .count();
        let first_mismatch = (0..rows).find(|&y| mine[y] != ffmpeg[y]);
        format!(
            "{label}: rows={rows} match={matches} mismatch={} first_mismatch={first_mismatch:?}",
            rows - matches
        )
    }

    /// Per-row SHA-256 digests (reduced 10-bit codes) of the first `count`
    /// software-decoded pictures, in emission order — the row-level oracle
    /// `ffmpeg_luma10_hashes` computes whole-plane hashes from, kept per row
    /// for the probe's byte diagnostics. `None` when no usable reference.
    fn probe_ffmpeg_luma10_row_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<Vec<String>>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::Av1,
            crate::media::Hardware::None,
            2,
            false,
        )
        .ok()?;
        let mut frames = Vec::new();
        for (index, sample) in samples.iter().enumerate() {
            if frames.len() >= count {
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
                        if frames.len() < count {
                            let info = frame.info();
                            if info.data[0].is_null() || info.linesize[0] <= 0 || info.ten_bit == 0
                            {
                                return None;
                            }
                            let high_bits = match info.kind {
                                crate::media::FRAME_YUV420P10 => false,
                                crate::media::FRAME_P010 => true,
                                _ => return None,
                            };
                            let rows = (info.height.max(0) as usize).min(display_height as usize);
                            let width = (display_width as usize * 2).min(info.linesize[0] as usize);
                            let mut frame_rows = Vec::with_capacity(rows);
                            // SAFETY: the software frame's plane 0 is host memory of
                            // linesize[0] x height, live while `frame` is (same
                            // contract as `ffmpeg_luma10_hashes`).
                            unsafe {
                                for y in 0..rows {
                                    let start = info.data[0].add(y * info.linesize[0] as usize);
                                    let row = std::slice::from_raw_parts(start, width);
                                    let mut digest = Sha256::new();
                                    for word in row.as_chunks::<2>().0 {
                                        let stored = u16::from_le_bytes(*word);
                                        let code = if high_bits {
                                            stored >> 6
                                        } else {
                                            stored & 0x3FF
                                        };
                                        digest.update(code.to_le_bytes());
                                    }
                                    frame_rows.push(format!("{:x}", digest.finalize()));
                                }
                            }
                            frames.push(frame_rows);
                        }
                    }
                    crate::media::Received::None => break,
                    crate::media::Received::Error => return None,
                }
            }
        }
        (frames.len() == count).then_some(frames)
    }

    /// Unpacks `count` LSB-first bit-packed 10-bit samples from a continuous
    /// byte stream (sample 0 in the low bits of byte 0, no per-sample or
    /// per-row padding). A short stream zero-pads the tail so match counts
    /// stay comparable; the packed DPB layout the laptop probe reads is the
    /// hardware's bit-packed surface, not the format's 16-bit words.
    /// Diagnostic only.
    fn unpack_lsb_packed10(bytes: &[u8], count: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(count);
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        for &byte in bytes {
            if out.len() >= count {
                break;
            }
            acc |= u32::from(byte) << bits;
            bits += 8;
            while bits >= 10 && out.len() < count {
                out.push((acc & 0x3FF) as u16);
                acc >>= 10;
                bits -= 10;
            }
        }
        out.resize(count, 0);
        out
    }

    /// Decodes `count` continuous LSB-first fields of `field_bits` bits
    /// from `bytes` (short streams zero-pad the tail). Diagnostic only.
    fn probe_decode_lsb_fields(bytes: &[u8], field_bits: u32, count: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(count);
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        for &byte in bytes {
            if out.len() >= count {
                break;
            }
            acc |= u32::from(byte) << bits;
            bits += 8;
            while bits >= field_bits && out.len() < count {
                out.push((acc & ((1u32 << field_bits) - 1)) as u16);
                acc >>= field_bits;
                bits -= field_bits;
            }
        }
        out.resize(count, 0);
        out
    }

    /// Decodes `count` continuous MSB-first 10-bit samples (bits taken
    /// most-significant first from each byte, value built MSB-first).
    /// Diagnostic only.
    fn probe_decode_msb10(bytes: &[u8], count: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(count);
        let mut acc: u32 = 0;
        let mut bits: u32 = 0;
        for &byte in bytes {
            if out.len() >= count {
                break;
            }
            acc = (acc << 8) | u32::from(byte);
            bits += 8;
            while bits >= 10 && out.len() < count {
                let shift = bits - 10;
                out.push(((acc >> shift) & 0x3FF) as u16);
                acc &= (1u32 << shift) - 1;
                bits -= 10;
            }
        }
        out.resize(count, 0);
        out
    }

    /// Sample-for-sample match counts over the first three rows for the
    /// candidate DPB transfer-read interpretations scored against the
    /// lease's expanded samples (`>> 6` codes): (a) LSB-first continuous
    /// 10-bit, (b) MSB-first continuous 10-bit, (c)/(d) the format's
    /// specified expanded-u16-LE layout, (e) expanded-u16-BE, (f)
    /// bit-reversed bytes then LSB-first 10-bit, (g) LSB-first continuous
    /// 12-bit fields masked to 10 bits — each bitstream candidate also in
    /// its per-row-reset form, since a copy engine writing packed rows
    /// into a staging pitch resets field alignment per row. Diagnostic
    /// only.
    struct ProbeCandidateScores {
        total: usize,
        lsb10_cont: usize,
        lsb10_row: usize,
        msb10_cont: usize,
        msb10_row: usize,
        spec_le: usize,
        spec_be: usize,
        bitrev_cont: usize,
        bitrev_row: usize,
        lsb12mask_cont: usize,
        lsb12mask_row: usize,
    }

    impl ProbeCandidateScores {
        fn best(&self) -> usize {
            self.lsb10_cont
                .max(self.lsb10_row)
                .max(self.msb10_cont)
                .max(self.msb10_row)
                .max(self.spec_le)
                .max(self.spec_be)
                .max(self.bitrev_cont)
                .max(self.bitrev_row)
                .max(self.lsb12mask_cont)
                .max(self.lsb12mask_row)
        }
    }

    fn probe_candidate_scores(
        dpb: &[u8],
        dpb_pitch: usize,
        lease: &[u8],
        lease_row_bytes: usize,
        texels_per_row: usize,
        components: usize,
    ) -> Option<ProbeCandidateScores> {
        if dpb_pitch == 0 || lease_row_bytes == 0 || !lease_row_bytes.is_multiple_of(2) {
            return None;
        }
        let samples_per_row = texels_per_row.checked_mul(components)?;
        let lease_words_per_row = lease_row_bytes / 2;
        if samples_per_row == 0 || lease_words_per_row < samples_per_row {
            return None;
        }
        let scored_rows = (lease.len() / lease_row_bytes).min(3);
        if scored_rows == 0 || dpb.len() < scored_rows.checked_mul(dpb_pitch)? {
            return None;
        }
        let total = scored_rows * samples_per_row;
        let lease_codes: Vec<u16> = (0..scored_rows)
            .flat_map(|y| {
                let row = &lease[y * lease_row_bytes..(y + 1) * lease_row_bytes];
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .take(samples_per_row)
                    .map(|word| u16::from_le_bytes(*word) >> 6)
                    .collect::<Vec<_>>()
            })
            .collect();
        let stream = &dpb[..scored_rows * dpb_pitch];
        let matches = |decoded: &[u16]| {
            decoded
                .iter()
                .zip(&lease_codes)
                .filter(|(a, b)| a == b)
                .count()
        };
        let row_matches = |decode_row: &dyn Fn(&[u8], usize) -> Vec<u16>| -> usize {
            (0..scored_rows)
                .map(|y| {
                    let row = &dpb[y * dpb_pitch..(y + 1) * dpb_pitch];
                    let decoded = decode_row(row, samples_per_row);
                    decoded
                        .iter()
                        .zip(&lease_codes[y * samples_per_row..(y + 1) * samples_per_row])
                        .filter(|(a, b)| a == b)
                        .count()
                })
                .sum()
        };
        let bitrev_stream: Vec<u8> = stream.iter().map(|b| b.reverse_bits()).collect();
        let spec = |big_endian: bool| -> usize {
            (0..scored_rows)
                .map(|y| {
                    let row = &dpb[y * dpb_pitch..(y + 1) * dpb_pitch];
                    (0..samples_per_row)
                        .filter(|&j| {
                            row.get(2 * j..2 * j + 2).is_some_and(|w| {
                                let word = if big_endian {
                                    u16::from_be_bytes([w[0], w[1]])
                                } else {
                                    u16::from_le_bytes([w[0], w[1]])
                                };
                                (word >> 6) == lease_codes[y * samples_per_row + j]
                            })
                        })
                        .count()
                })
                .sum()
        };
        Some(ProbeCandidateScores {
            total,
            lsb10_cont: matches(&probe_decode_lsb_fields(stream, 10, total)),
            lsb10_row: row_matches(&|row, n| probe_decode_lsb_fields(row, 10, n)),
            msb10_cont: matches(&probe_decode_msb10(stream, total)),
            msb10_row: row_matches(&|row, n| probe_decode_msb10(row, n)),
            spec_le: spec(false),
            spec_be: spec(true),
            bitrev_cont: matches(&probe_decode_lsb_fields(&bitrev_stream, 10, total)),
            bitrev_row: row_matches(&|row, n| {
                let reversed: Vec<u8> = row.iter().map(|b| b.reverse_bits()).collect();
                probe_decode_lsb_fields(&reversed, 10, n)
            }),
            lsb12mask_cont: matches(
                &probe_decode_lsb_fields(stream, 12, total)
                    .iter()
                    .map(|v| v & 0x3FF)
                    .collect::<Vec<_>>(),
            ),
            lsb12mask_row: row_matches(&|row, n| {
                probe_decode_lsb_fields(row, 12, n)
                    .iter()
                    .map(|v| v & 0x3FF)
                    .collect()
            }),
        })
    }

    fn probe_print_candidate_scores(tag: &str, s: &ProbeCandidateScores) {
        let pct = |m: usize| m * 100 / s.total.max(1);
        eprintln!(
            "probe-cand {tag}: total={} lsb10_cont={}({}%) lsb10_row={}({}%) \
             msb10_cont={}({}%) msb10_row={}({}%) spec_le={}({}%) spec_be={}({}%) \
             bitrev_cont={}({}%) bitrev_row={}({}%) lsb12mask_cont={}({}%) \
             lsb12mask_row={}({}%)",
            s.total,
            s.lsb10_cont,
            pct(s.lsb10_cont),
            s.lsb10_row,
            pct(s.lsb10_row),
            s.msb10_cont,
            pct(s.msb10_cont),
            s.msb10_row,
            pct(s.msb10_row),
            s.spec_le,
            pct(s.spec_le),
            s.spec_be,
            pct(s.spec_be),
            s.bitrev_cont,
            pct(s.bitrev_cont),
            s.bitrev_row,
            pct(s.bitrev_row),
            s.lsb12mask_cont,
            pct(s.lsb12mask_cont),
            s.lsb12mask_row,
            pct(s.lsb12mask_row),
        );
    }

    /// Sample-for-sample match counts between a DPB-direct plane read under
    /// three packed-10 interpretations and the lease's expanded samples
    /// (`>> 6`): per-row packed (each tight row an independent bitstream of
    /// `width` samples), continuous packed (one bitstream over the whole
    /// extracted plane), and plane-interleaved packed (per two luma rows a
    /// chroma row of `width` samples — `width/2` B/R pairs — follows in the
    /// same bitstream; only luma samples compare). `total` is the luma
    /// sample count; a count equal to it under one interpretation identifies
    /// that layout definitively. Pure CPU logic on staging bytes.
    /// Diagnostic only.
    struct Packed10Matches {
        per_row: usize,
        continuous: usize,
        interleaved: usize,
        total: usize,
    }

    impl Packed10Matches {
        fn best(&self) -> usize {
            self.per_row.max(self.continuous).max(self.interleaved)
        }
    }

    fn probe_packed10_matches(
        dpb_plane: &[u8],
        dpb_row_bytes: usize,
        lease_plane: &[u8],
        lease_row_bytes: usize,
    ) -> Option<Packed10Matches> {
        if dpb_row_bytes == 0
            || dpb_row_bytes != lease_row_bytes
            || !lease_row_bytes.is_multiple_of(2)
        {
            return None;
        }
        let width = lease_row_bytes / 2;
        let height = lease_plane.len() / lease_row_bytes;
        if width == 0 || height == 0 || dpb_plane.len() < height * dpb_row_bytes {
            return None;
        }
        let lease_samples: Vec<u16> = lease_plane
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| u16::from_le_bytes(*word) >> 6)
            .collect();
        let total = width * height;
        let per_row = dpb_plane
            .chunks_exact(dpb_row_bytes)
            .take(height)
            .enumerate()
            .map(|(y, row)| {
                unpack_lsb_packed10(row, width)
                    .iter()
                    .zip(&lease_samples[y * width..(y + 1) * width])
                    .filter(|(a, b)| a == b)
                    .count()
            })
            .sum();
        let continuous_samples = unpack_lsb_packed10(dpb_plane, total);
        let continuous = continuous_samples
            .iter()
            .zip(&lease_samples)
            .filter(|(a, b)| a == b)
            .count();
        // Interleaved: one continuous stream of luma rows with a chroma row
        // (`width` B/R-pair samples) after every two luma rows.
        let band_samples: usize = (0..height)
            .step_by(2)
            .map(|y| width + if y + 1 < height { width } else { 0 } + width)
            .sum();
        let stream = unpack_lsb_packed10(dpb_plane, band_samples);
        let mut interleaved = 0usize;
        let mut at = 0usize;
        for y in (0..height).step_by(2) {
            for row in [y, y + 1] {
                if row < height {
                    interleaved += stream[at..at + width]
                        .iter()
                        .zip(&lease_samples[row * width..(row + 1) * width])
                        .filter(|(a, b)| a == b)
                        .count();
                    at += width;
                }
            }
            at += width; // the band's chroma row
        }
        Some(Packed10Matches {
            per_row,
            continuous,
            interleaved,
            total,
        })
    }

    /// Byte-level print for one pictured hint: hex prefixes (first 128
    /// bytes) of plane-0 rows 0/1/540 from the DPB-direct copy and the
    /// output-lease copy side by side with their staging shapes, the
    /// per-row DPB==lease match summary, and — when the software reference
    /// is available — reduced-code per-row compares of both copies against
    /// FFmpeg. Diagnostic only: prints, never asserts.
    #[allow(clippy::too_many_arguments)]
    fn probe_print_byte_diagnostics(
        tag: &str,
        dpb_plane: &[u8],
        dpb_offset: u64,
        dpb_pitch: u64,
        dpb_row_bytes: usize,
        lease_plane: &[u8],
        lease_offset: u64,
        lease_pitch: u64,
        lease_row_bytes: usize,
        ffmpeg_rows: Option<&[String]>,
    ) {
        eprintln!(
            "probe-bytes {tag}: dpb_direct staging_offset={dpb_offset} staging_pitch={dpb_pitch} \
             buffer_row_bytes={dpb_row_bytes} len={} | lease staging_offset={lease_offset} \
             staging_pitch={lease_pitch} buffer_row_bytes={lease_row_bytes} len={}",
            dpb_plane.len(),
            lease_plane.len()
        );
        for row in [0usize, 1, 540] {
            eprintln!(
                "probe-bytes {tag} row{row} dpb={} lease={}",
                probe_row_prefix(dpb_plane, dpb_row_bytes, row, 128),
                probe_row_prefix(lease_plane, lease_row_bytes, row, 128)
            );
        }
        if dpb_row_bytes == lease_row_bytes && dpb_row_bytes != 0 {
            eprintln!(
                "probe-rows {tag} dpb-vs-lease (raw row sha256): {}",
                probe_row_match_summary(dpb_plane, lease_plane, dpb_row_bytes)
            );
        } else {
            eprintln!(
                "probe-rows {tag} dpb-vs-lease: SKIPPED (row_bytes differ: dpb={dpb_row_bytes} \
                 lease={lease_row_bytes})"
            );
        }
        match ffmpeg_rows {
            Some(ffmpeg) => {
                eprintln!(
                    "probe-rows {tag} {}",
                    probe_row_hash_compare(
                        "dpb-vs-ffmpeg (reduced codes)",
                        &probe_reduced_row_hashes(dpb_plane, dpb_row_bytes),
                        ffmpeg
                    )
                );
                eprintln!(
                    "probe-rows {tag} {}",
                    probe_row_hash_compare(
                        "lease-vs-ffmpeg (reduced codes)",
                        &probe_reduced_row_hashes(lease_plane, lease_row_bytes),
                        ffmpeg
                    )
                );
            }
            None => eprintln!(
                "probe-rows {tag} ffmpeg-row-compare: UNAVAILABLE (no software reference rows)"
            ),
        }
        // Packed-layout identification: sample-for-sample match counts of
        // the DPB-direct bytes (unpacked three ways) against the lease's
        // expanded samples. A count equal to total under exactly one
        // interpretation names the DPB layout definitively.
        match probe_packed10_matches(dpb_plane, dpb_row_bytes, lease_plane, lease_row_bytes) {
            Some(m) => eprintln!(
                "probe-packed {tag}: total_samples={} per_row_match={} \
                 continuous_match={} interleaved_match={}",
                m.total, m.per_row, m.continuous, m.interleaved
            ),
            None => eprintln!(
                "probe-packed {tag}: SKIPPED (plane shapes differ: dpb_row_bytes={dpb_row_bytes} \
                 lease_row_bytes={lease_row_bytes})"
            ),
        }
        // Candidate-interpretation scoring over rows 0..2 (plane 0,
        // one component per texel): every interpretation's match rate
        // against the lease's expanded samples (see
        // `probe_candidate_scores`). A ~100% score names the DPB layout.
        match probe_candidate_scores(
            dpb_plane,
            dpb_row_bytes,
            lease_plane,
            lease_row_bytes,
            lease_row_bytes / 2,
            1,
        ) {
            Some(scores) => probe_print_candidate_scores(tag, &scores),
            None => eprintln!(
                "probe-cand {tag}: SKIPPED (plane shapes differ: dpb_row_bytes={dpb_row_bytes} \
                 lease_row_bytes={lease_row_bytes})"
            ),
        }
    }

    /// Creation/memory facts for one picture image: `get_image_memory_
    /// requirements2` size/alignment/memoryTypeBits, the DEVICE_LOCAL memory
    /// type `make_picture_image` picks from those bits (recomputed — the
    /// slot stores only the memory handle), the bind offset used (0), the
    /// create flags, OPTIMAL tiling, coded extent and array layers, plus raw
    /// `get_image_subresource_layout` values for the PLANE_0 / PLANE_1 /
    /// COLOR aspects. OPTIMAL layouts are unspecified per spec, so insane
    /// looking values are flagged but still printed. Diagnostic only.
    fn probe_print_image_facts(
        session: &Session,
        label: &str,
        image: vk::Image,
        format: vk::Format,
        create_flags: vk::ImageCreateFlags,
        array_layers: u32,
    ) {
        use ash::vk::Handle;
        // SAFETY: plain Vulkan queries on this session's device and images.
        unsafe {
            let mem_props = session
                .instance
                .get_physical_device_memory_properties(session.physical_device);
            let mut requirements2 = vk::MemoryRequirements2::default();
            session.device.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2::default().image(image),
                &mut requirements2,
            );
            let mr = requirements2.memory_requirements;
            let chosen = find_memory_type(
                &mem_props,
                mr.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            );
            eprintln!(
                "probe-mem {label}: image={:#x} format={:#x} create_flags={:#x} tiling=OPTIMAL \
                 extent={}x{}x1 array_layers={array_layers} req_size={} req_alignment={} \
                 req_memoryTypeBits={:#x} chosen_memory_type={chosen:?} bind_offset=0",
                image.as_raw(),
                format.as_raw(),
                create_flags.as_raw(),
                session.coded.width,
                session.coded.height,
                mr.size,
                mr.alignment,
                mr.memory_type_bits
            );
            for (name, aspect) in [
                ("PLANE_0", vk::ImageAspectFlags::PLANE_0),
                ("PLANE_1", vk::ImageAspectFlags::PLANE_1),
                ("COLOR", vk::ImageAspectFlags::COLOR),
            ] {
                let layout = session.device.get_image_subresource_layout(
                    image,
                    vk::ImageSubresource {
                        aspect_mask: aspect,
                        mip_level: 0,
                        array_layer: 0,
                    },
                );
                let insane =
                    layout.row_pitch == 0 || layout.offset > mr.size || layout.row_pitch > mr.size;
                eprintln!(
                    "probe-mem {label} layout {name}: offset={} row_pitch={} size={} \
                     array_pitch={} depth_pitch={} insane_looking={insane} \
                     (OPTIMAL tiling: unspecified per spec, printed raw)",
                    layout.offset,
                    layout.row_pitch,
                    layout.size,
                    layout.array_pitch,
                    layout.depth_pitch
                );
            }
        }
    }

    /// Whole-image COLOR-aspect alternative read of DPB slot `dpb`, printed
    /// against the lease and FFmpeg hashes. The packed 3PACK16 plane-0 bytes
    /// and the R16-expanded lease bytes differ by construction, so the
    /// `>> 6`-reduced hash is the comparison shape; a match indicts the
    /// per-plane copy regions, a mismatch with identical structure does not
    /// by itself clear the DPB layout (see the row-0 hex). Diagnostic only.
    fn probe_print_whole_color(
        session: &mut Session,
        dpb: usize,
        tag: &str,
        lease_hash: &str,
        expected_ffmpeg: &str,
    ) {
        use sha2::{Digest, Sha256};
        match probe_whole_color_from_dpb_to_host(session, dpb) {
            Ok((packed, offset, pitch, row_bytes)) => {
                let raw_hash = format!("{:x}", Sha256::digest(&packed));
                let reduced_hash = format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&packed)));
                eprintln!(
                    "probe-whole {tag} dpb={dpb}: staging_offset={offset} staging_pitch={pitch} \
                     row_bytes={row_bytes} packed_len={} raw_hash={raw_hash} \
                     reduced_hash={reduced_hash} reduced_matches_lease={} \
                     reduced_matches_ffmpeg={} raw_matches_lease={} raw_matches_ffmpeg={} row0={}",
                    packed.len(),
                    reduced_hash == lease_hash,
                    reduced_hash == expected_ffmpeg,
                    raw_hash == lease_hash,
                    raw_hash == expected_ffmpeg,
                    probe_row_prefix(&packed, row_bytes, 0, 128)
                );
            }
            Err(e) => {
                eprintln!("probe-whole {tag} dpb={dpb}: FAILED (diagnostic only): {e:?}");
            }
        }
    }

    /// TEMPORARY-DIAGNOSTIC probe (kept ignored, useful on the laptop):
    /// why do the 10-bit gate's show-existing pictures (#3/#5, hints 2/4)
    /// hash wrong while coded pictures — including hints 1/3, which decode
    /// referencing the same DPB slots — match FFmpeg? For EVERY picture of
    /// the first 8 AUs (hidden included; the immediate-setup check drains
    /// the ring per picture, so this probe's timing is deliberately not the
    /// gate's) it prints an allocation-trace line: planned setup DPB from
    /// `plan_av1_setup` on the pre-decode mirror, the session's recorded
    /// actually-submitted setup index/image and taken output image
    /// (`last_setup_dpb`/`last_setup_image`/`last_output_image`), the DPB the
    /// apply_refresh landed on, and — for coded pictures — the plane-0 hash
    /// copied DIRECTLY from the setup DPB image immediately after its decode
    /// (`probe_plane0_from_dpb_to_host`), identified against the FFmpeg hash
    /// by hint. For show-existing pictures it additionally hashes EVERY DPB
    /// image and identifies which hint each holds. It asserts (aggregated,
    /// after the full trace prints): the recorded submitted setup index
    /// equals the plan for every coded picture, and for every show-existing
    /// picture (hints 2/4) the lease hash equals FFmpeg while the packed
    /// DPB-direct read unpacks sample-for-sample onto that lease under the
    /// production unpack (`unpack_dpb_packed12_plane` — the expanded
    /// direct hash cannot match by construction). The per-candidate match
    /// rates (`probe-cand` lines, rows 0..2, plus plane 1 at hint 0 when
    /// plane 0 identifies) stay diagnostic prints for naming the layout
    /// if the production interpretation is wrong.
    ///
    /// Code-reading verdicts this probe tests (vk_decode_av1.rs):
    /// - REFUTED layer suspect: `copy_dpb_slot_to_output` derives the layer
    ///   via `dpb_view_and_layer` (slot only when layered, else 0) and the
    ///   image via `dpb_image_and_layers`, so `show_existing_src_range`/
    ///   `show_existing_copy_regions` never name a nonexistent layer in
    ///   either mode; the pre-80ed85e780 form used the same derivation.
    /// - REFUTED allocation-authority suspect at the CPU level:
    ///   `decode_picture`/planner, the submitted `pSetupReferenceSlot`, and
    ///   `apply_refresh` already shared one index, and the output pool is a
    ///   separate image pool from `dpb_images`; the trace now records the
    ///   submitted index from the slot struct itself and asserts the
    ///   planner agreement on the laptop, so any runtime divergence (or a
    ///   future regression) is visible per picture.
    /// - REFUTED for the gate sync suspect: the copy signals the timeline at
    ///   the COPY stage (`run_copy_submit`) but every copy submit is
    ///   fence-waited in place, and `copy_plane0_to_host` never waits the
    ///   timeline (it drains the ring, already empty post-copy), so a
    ///   stage/value gap cannot change gate hashes.
    /// - Remaining, discriminated by this trace: (1) the setup write never
    ///   lands in the planned DPB image (immediate setup hash already wrong
    ///   while the coded dst/lease hash matches — hidden pictures' dst is
    ///   never gate-hashed, so this was invisible until show-existing);
    ///   (2) an intervening submit overwrites the image (immediate hash
    ///   right, show-existing direct hash wrong, and the hash-all-DPB dump
    ///   shows another hint in the resolved slot); (3) transfer-read of the
    ///   DPB image (or its identity at runtime) is wrong while
    ///   decode-hardware reference reads are right.
    ///
    /// Byte-level additions for hint 0 (keyframe, single-picture AU 0 — the
    /// cleanest case) and hint 2 (AU 1 show-existing): hex prefixes (first
    /// 128 bytes) of plane-0 rows 0/1/540 from the DPB-direct copy and the
    /// output-lease copy side by side with the staging pitch/row sizes each
    /// extraction used, per-row DPB==lease match counts with the first
    /// mismatching row, reduced-code per-row compares against FFmpeg when
    /// the software reference is available, DPB0 vs output-pool
    /// creation/memory facts (requirements2, chosen memory type, bind
    /// offset, create flags, raw subresource layouts), and one whole-image
    /// COLOR-aspect DPB read as a packed plane-0 alternative. All of it is
    /// diagnostic-only print: the only asserts stay the authority ones.
    ///
    /// NEVER RUN HERE: this host is banned from Vulkan decode execution.
    #[test]
    #[ignore = "DIAGNOSTIC probe: needs a GPU with VK_KHR_video_decode_queue + \
                VK_KHR_video_decode_av1 (10-bit 4:2:0); run with --ignored \
                --nocapture on the laptop (never the banned host)"]
    fn vk_decode_av1_profile0_10bit_show_existing_probe() {
        use ash::vk::Handle;
        use sha2::{Digest, Sha256};
        let samples = clip10_samples();
        let mut parser = Av1Parser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        assert_eq!(params.seq_profile, 0, "Profile 0 fixture");
        assert_eq!(params.bit_depth, 10, "10-bit fixture");
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode_av1 show-existing probe: UNSUPPORTED here: {error}");
                return;
            }
        };
        assert_eq!(
            session.output_format.as_raw(),
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16.as_raw(),
            "a Profile 0 10-bit session opens the 10-bit two-plane output, never 8-bit"
        );
        // 32 hashes so every DPB content can be identified by hint (this
        // fixture's shown hints are 0,1,2,... in display order, so hash[i]
        // is hint i's FFmpeg hash).
        let ffmpeg_hashes = ffmpeg_luma10_hashes(
            &samples,
            32,
            params.max_frame_width,
            params.max_frame_height,
        );
        eprintln!(
            "vk_decode_av1 show-existing probe: mode={} layered={} layered_array_layers={} \
             dpb_images_len={} dpb_format={:#x} output_format={:#x} coded={}x{} \
             copy_family={} queue_family={} same_family={}",
            session.mode(),
            session.is_layered(),
            session.layered_array_layers,
            session.dpb_images.len(),
            session.format.as_raw(),
            session.output_format.as_raw(),
            session.coded.width,
            session.coded.height,
            session.copy_family,
            session.queue_family,
            session.copy_family == session.queue_family,
        );
        let identify = |hash: &str| -> String {
            ffmpeg_hashes
                .as_ref()
                .and_then(|hashes| hashes.iter().position(|h| h == hash))
                .map_or_else(
                    || format!("?{}", &hash[..hash.len().min(8)]),
                    |hint_id| format!("hint{hint_id}"),
                )
        };
        // Row-level FFmpeg oracle for the byte diagnostics (first 8 shown
        // pictures in emission order; this fixture's shown hints are
        // 0,1,2,... so row set [hint] is hint's reference, like the hashes).
        let ffmpeg_row_hashes = probe_ffmpeg_luma10_row_hashes(
            &samples,
            8,
            params.max_frame_width,
            params.max_frame_height,
        );
        match &ffmpeg_row_hashes {
            Some(frames) => eprintln!(
                "vk_decode_av1 show-existing probe: ffmpeg row hashes available for \
                 {} frame(s) (byte diagnostics compare per row)",
                frames.len()
            ),
            None => eprintln!(
                "vk_decode_av1 show-existing probe: ffmpeg row hashes unavailable; \
                 byte diagnostics skip the FFmpeg row compare (DPB-vs-lease only)"
            ),
        }
        // Creation/memory facts for DPB slot 0 vs the first pooled output
        // image (taken and returned, so the decode loop below is unaffected;
        // the returned slot is the next take, i.e. hint 0's lease image).
        if let Some(dpb0) = session.dpb_images.first() {
            let layers = if session.is_layered() {
                session.layered_array_layers
            } else {
                1
            };
            probe_print_image_facts(
                &session,
                "dpb0",
                dpb0.image,
                session.format,
                session.dpb_create_flags,
                layers,
            );
        } else {
            eprintln!("probe-mem dpb0: no DPB images in this session");
        }
        match session.output_pool.take() {
            Some(slot) => {
                probe_print_image_facts(
                    &session,
                    "output0-pool",
                    slot.image,
                    session.output_format,
                    session.output_create_flags,
                    1,
                );
                session.output_pool.give_back(slot);
            }
            None => eprintln!(
                "probe-mem output0-pool: output pool empty (mode={:?})",
                session.mode()
            ),
        }
        let mut parser = Av1Parser::new();
        let mut authority_ok = true;
        let mut show_existing_ok = true;
        let mut any_show_existing = false;
        for (index, au) in samples.iter().take(8).enumerate() {
            let pictures = parser
                .parse_access_unit_multi(au)
                .unwrap_or_else(|e| panic!("probe AU {index}: {e}"));
            for (pic_idx, info) in pictures.iter().enumerate() {
                let hint = info.frame.order_hint;
                let frame = &info.frame;
                // Pre-decode mirror view (read-only): the same planner the
                // session submits for coded pictures, and the resolved DPB
                // for show-existing (which never mutates the mirror, so this
                // is also the copy's source).
                let planned = if frame.show_existing_frame {
                    None
                } else {
                    Some(
                        plan_av1_setup(&session.slot_mirror, frame)
                            .unwrap_or_else(|e| panic!("probe AU {index} pic {pic_idx} plan: {e}")),
                    )
                };
                let resolved = frame.show_existing_frame.then(|| {
                    session
                        .slot_mirror
                        .resolve_show_existing(frame)
                        .unwrap_or_else(|e| panic!("probe AU {index} resolve: {e}"))
                });
                let decoded = session
                    .decode_picture(au, info)
                    .unwrap_or_else(|e| panic!("probe native decode AU {index}: {e}"));
                let expected = ffmpeg_hashes
                    .as_ref()
                    .and_then(|hashes| hashes.get(hint as usize))
                    .map_or("UNAVAILABLE", String::as_str);
                // The production lease plane is retained (not just its hash)
                // so the hint 0/2 byte diagnostics can cross-check the
                // probe-core lease read against it.
                let (lease_hash, lease_plane) = if picture_is_shown(info) {
                    let plane = session
                        .copy_plane0_to_host(decoded.output_image)
                        .unwrap_or_else(|e| panic!("probe lease copy AU {index}: {e}"));
                    let hash = format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&plane)));
                    (hash, Some(plane))
                } else {
                    ("n/a".to_owned(), None)
                };
                match planned {
                    Some(plan) => {
                        let actual_ok = session.last_setup_dpb == Some(plan.setup_dpb)
                            && decoded.slot == plan.setup_dpb;
                        authority_ok &= actual_ok;
                        // The DPB the apply_refresh landed on (first refreshed
                        // slot's image after the decode).
                        let apply_dpb = (0..8)
                            .find(|&slot| (frame.refresh_frame_flags >> slot) & 1 == 1)
                            .and_then(|slot| session.slot_mirror.dpb_of(slot));
                        // Immediate setup-write check: copy plane 0 straight
                        // from the planned setup DPB image right after this
                        // decode (drains the ring — probe-only timing).
                        let (
                            setup_plane,
                            setup_image,
                            setup_layer,
                            setup_vec_idx,
                            setup_offset,
                            setup_pitch,
                            setup_row_bytes,
                        ) = probe_plane0_from_dpb_to_host(&mut session, plan.setup_dpb)
                            .unwrap_or_else(|e| {
                                panic!("probe setup copy AU {index} pic {pic_idx}: {e}")
                            });
                        let setup_hash =
                            format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&setup_plane)));
                        eprintln!(
                            "probe AU {index} pic {pic_idx} kind=coded hint={hint} \
                             shown={} refresh={:#010b} refs_dpb={:?} \
                             planned_setup={} actual_setup={:?} decoded_slot={} \
                             apply_dpb={apply_dpb:?} authority_ok={actual_ok} \
                             setup_vec_idx={setup_vec_idx} setup_layer={setup_layer} \
                             setup_handle={:#x} recorded_setup_handle={:#x} \
                             output_handle={:#x} lease_hash={lease_hash} lease_match={} \
                             setup_hash={setup_hash} setup_identified={} \
                             expected_ffmpeg={expected} setup_match={}",
                            picture_is_shown(info),
                            frame.refresh_frame_flags,
                            plan.ref_dpbs,
                            plan.setup_dpb,
                            session.last_setup_dpb,
                            decoded.slot,
                            setup_image.as_raw(),
                            session.last_setup_image.as_raw(),
                            session.last_output_image.as_raw(),
                            lease_hash == expected,
                            identify(&setup_hash),
                            setup_hash == expected,
                        );
                        // Byte-level diagnostics for the cleanest case: the
                        // hint 0 keyframe (single-picture AU 0), DPB-direct
                        // setup copy vs output-lease copy of the same picture.
                        if hint == 0 {
                            if let Some(prod_lease) = &lease_plane {
                                eprintln!(
                                    "probe-bytes hint0 production-lease len={} hash={lease_hash}",
                                    prod_lease.len()
                                );
                            }
                            match probe_plane0_from_output_to_host(
                                &mut session,
                                decoded.output_image,
                            ) {
                                Ok((lease_probe_plane, lease_offset, lease_pitch, lease_rb)) => {
                                    let probe_hash = format!(
                                        "{:x}",
                                        Sha256::digest(vk10_luma_code_bytes(&lease_probe_plane))
                                    );
                                    eprintln!(
                                        "probe-bytes hint0 lease-probe hash={probe_hash} \
                                         matches_production_lease={}",
                                        probe_hash == lease_hash
                                    );
                                    probe_print_byte_diagnostics(
                                        "hint0",
                                        &setup_plane,
                                        setup_offset,
                                        setup_pitch,
                                        setup_row_bytes,
                                        &lease_probe_plane,
                                        lease_offset,
                                        lease_pitch,
                                        lease_rb,
                                        ffmpeg_row_hashes
                                            .as_ref()
                                            .and_then(|f| f.get(hint as usize))
                                            .map(Vec::as_slice),
                                    );
                                    // Plane-1 scoring, only when a plane-0
                                    // interpretation already hits 100% over
                                    // rows 0..2 (the packed layout then
                                    // presumably repeats per plane, with
                                    // two components per chroma texel).
                                    // Diagnostic only.
                                    let identified = probe_candidate_scores(
                                        &setup_plane,
                                        setup_row_bytes,
                                        &lease_probe_plane,
                                        lease_rb,
                                        lease_rb / 2,
                                        1,
                                    )
                                    .is_some_and(|s| s.best() == s.total);
                                    if identified {
                                        match probe_plane1_from_dpb_to_host(
                                            &mut session,
                                            plan.setup_dpb,
                                        ) {
                                            Ok((dpb_plane1, _o, _p, pitch1)) => {
                                                match probe_plane1_from_output_to_host(
                                                    &mut session,
                                                    decoded.output_image,
                                                ) {
                                                    Ok((lease_plane1, _o, _p, rb1)) => {
                                                        match probe_candidate_scores(
                                                            &dpb_plane1,
                                                            pitch1,
                                                            &lease_plane1,
                                                            rb1,
                                                            rb1 / 4,
                                                            2,
                                                        ) {
                                                            Some(s1) => {
                                                                probe_print_candidate_scores(
                                                                    "hint0-plane1",
                                                                    &s1,
                                                                )
                                                            }
                                                            None => eprintln!(
                                                                "probe-cand hint0-plane1: SKIPPED \
                                                                 (plane shapes differ)"
                                                            ),
                                                        }
                                                    }
                                                    Err(e) => eprintln!(
                                                        "probe-cand hint0-plane1 lease read \
                                                         FAILED (diagnostic only): {e:?}"
                                                    ),
                                                }
                                            }
                                            Err(e) => eprintln!(
                                                "probe-cand hint0-plane1 dpb read FAILED \
                                                 (diagnostic only): {e:?}"
                                            ),
                                        }
                                    }
                                }
                                Err(e) => eprintln!(
                                    "probe-bytes hint0 lease-probe FAILED (diagnostic only): {e:?}"
                                ),
                            }
                            probe_print_whole_color(
                                &mut session,
                                plan.setup_dpb,
                                "hint0",
                                &lease_hash,
                                expected,
                            );
                        }
                    }
                    None => {
                        let dpb = resolved.expect("show-existing resolves before decode");
                        any_show_existing = true;
                        let (
                            direct_plane,
                            src_image,
                            src_layer,
                            vec_idx,
                            direct_offset,
                            direct_pitch,
                            direct_row_bytes,
                        ) = probe_plane0_from_dpb_to_host(&mut session, dpb)
                            .unwrap_or_else(|e| panic!("probe direct DPB copy AU {index}: {e}"));
                        let direct_hash =
                            format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&direct_plane)));
                        // The DPB-direct read returns the packed hardware
                        // layout, so its expanded hash cannot match FFmpeg
                        // by construction: the production checks are the
                        // lease (show-existing output) hash == FFmpeg and
                        // the production unpack
                        // (`unpack_dpb_packed12_plane`, the same function
                        // the production path runs) landing
                        // sample-for-sample on that lease — the gate is
                        // the assertion, the candidate scores above stay
                        // diagnostic for identifying the layout if the
                        // production interpretation is wrong.
                        let packed_row_bytes = session.display.0 as usize * 2;
                        let unpacked_ok = lease_plane.as_ref().is_some_and(|lease| {
                            unpack_dpb_packed12_plane(
                                &direct_plane,
                                packed_row_bytes,
                                session.display.0 as usize,
                                session.display.1 as usize,
                                1,
                            )
                            .is_ok_and(|unpacked| &unpacked == lease)
                        });
                        show_existing_ok &= lease_hash == expected && unpacked_ok;
                        // What every DPB image actually holds right now,
                        // identified by hint against the FFmpeg hashes.
                        let mut contents: Vec<String> = Vec::new();
                        for cand in 0..session.slot_mirror.capacity() {
                            let (plane, ..) = probe_plane0_from_dpb_to_host(&mut session, cand)
                                .unwrap_or_else(|e| {
                                    panic!("probe hash-all AU {index} dpb {cand}: {e}")
                                });
                            let h = format!("{:x}", Sha256::digest(vk10_luma_code_bytes(&plane)));
                            contents.push(format!("{cand}:{}", identify(&h)));
                        }
                        eprintln!(
                            "probe AU {index} pic {pic_idx} kind=show_existing hint={hint} \
                             slot_to_show={} mirror_dpb={dpb} decoded_slot={} \
                             images_vec_idx={vec_idx} src_layer={src_layer} \
                             src_handle={:#x} vec_handle={:#x} dpb_format={:#x} \
                             coded={}x{} display={}x{} layered={} \
                             direct_hash={direct_hash} direct_identified={} \
                             lease_hash={lease_hash} \
                             expected_ffmpeg={expected} direct_match={} lease_match={} \
                             dpb_contents=[{}]",
                            frame.frame_to_show_map_idx,
                            decoded.slot,
                            src_image.as_raw(),
                            session.dpb_images[vec_idx].image.as_raw(),
                            session.format.as_raw(),
                            session.coded.width,
                            session.coded.height,
                            session.display.0,
                            session.display.1,
                            session.is_layered(),
                            identify(&direct_hash),
                            direct_hash == expected,
                            lease_hash == expected,
                            contents.join(","),
                        );
                        // Byte-level diagnostics for hint 2 (AU 1
                        // show-existing): post-copy DPB-direct vs the
                        // show-existing lease of the same picture — these
                        // should be identical after the DPB->output copy.
                        if hint == 2 {
                            if let Some(prod_lease) = &lease_plane {
                                eprintln!(
                                    "probe-bytes hint2 production-lease len={} hash={lease_hash}",
                                    prod_lease.len()
                                );
                            }
                            match probe_plane0_from_output_to_host(
                                &mut session,
                                decoded.output_image,
                            ) {
                                Ok((lease_probe_plane, lease_offset, lease_pitch, lease_rb)) => {
                                    let probe_hash = format!(
                                        "{:x}",
                                        Sha256::digest(vk10_luma_code_bytes(&lease_probe_plane))
                                    );
                                    eprintln!(
                                        "probe-bytes hint2 lease-probe hash={probe_hash} \
                                         matches_production_lease={}",
                                        probe_hash == lease_hash
                                    );
                                    probe_print_byte_diagnostics(
                                        "hint2",
                                        &direct_plane,
                                        direct_offset,
                                        direct_pitch,
                                        direct_row_bytes,
                                        &lease_probe_plane,
                                        lease_offset,
                                        lease_pitch,
                                        lease_rb,
                                        ffmpeg_row_hashes
                                            .as_ref()
                                            .and_then(|f| f.get(hint as usize))
                                            .map(Vec::as_slice),
                                    );
                                }
                                Err(e) => eprintln!(
                                    "probe-bytes hint2 lease-probe FAILED (diagnostic only): {e:?}"
                                ),
                            }
                            probe_print_whole_color(
                                &mut session,
                                dpb,
                                "hint2",
                                &lease_hash,
                                expected,
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "vk_decode_av1 show-existing probe: done authority_ok={authority_ok} \
             show_existing_ok={show_existing_ok}"
        );
        assert!(
            authority_ok,
            "the session's submitted setup index diverged from plan_av1_setup \
             (see the allocation trace above)"
        );
        if ffmpeg_hashes.is_some() && any_show_existing {
            assert!(
                show_existing_ok,
                "a show-existing lease hash != FFmpeg, or its packed DPB-direct \
                 read does not probe-unpack sample-for-sample onto the lease \
                 under the production unpack (see the trace and probe-cand \
                 lines above)"
            );
        }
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
    /// explicit bench-only `wait_timeline` on the lease's value.
    /// `throughput_au_s` is the timed AUs over the wall clock of the five
    /// timed passes. It excludes the Phase-1 parse (before the interval
    /// opens), the gate's plane-0 host copy (not done here) and the lease
    /// drop. A fresh parser per pass replays the gate's parse sequence
    /// identically; the first AU's key frame refreshes the session slot
    /// mirror. NEVER RUN HERE: this host is banned from Vulkan decode
    /// execution (see the module header).
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_av1; \
                run with --ignored --nocapture on a suitable host (never the banned one)"]
    fn gpu_bench_av1_vk_decode_latency() {
        use std::time::Instant;
        let samples = clip_samples();
        let mut parser = Av1Parser::new();
        let first = parser
            .parse_access_unit(&samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("BENCH gpu_bench_av1_vk_decode_latency unsupported: {error}");
                return;
            }
        };
        // Warmup: one full untimed pass (fresh parser, like each timed pass).
        {
            let mut parser = Av1Parser::new();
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
            let mut parser = Av1Parser::new();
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
                session
                    .wait_timeline(decoded.semaphore_value)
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
            "BENCH gpu_bench_av1_vk_decode_latency codec=av1 api=vk au_per_pass={} \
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

    /// Luma hashes (SHA-256 over tight display rows) of the first `count`
    /// software-decoded AV1 pictures, or `None` when the software decoder
    /// cannot run here. The bundled clip is 8-bit, so the hash compare this
    /// feeds is exercised 8-bit only; a 10-bit software frame's rows are read
    /// tight at 2 bytes/sample here, but equality with the Vulkan `R16` copy
    /// is not claimed (see the H.264 gate's helper).
    fn ffmpeg_luma_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::Av1,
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
                            // SAFETY: the software frame's plane 0 is host
                            // memory of linesize[0] x height, live while
                            // `frame` is.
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
    /// the Vulkan copy, so the Profile 0 gate compares codes, not stored layouts. The
    /// software plane's layout is read from its frame kind: `FRAME_YUV420P10` samples
    /// sit in the low bits, `FRAME_P010` samples in the high bits; any other kind, or a
    /// non-10-bit frame, yields `None` (no usable reference) rather than a hash over
    /// the wrong plane.
    fn ffmpeg_luma10_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::Av1,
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
                                crate::media::FRAME_YUV420P10 => false,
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
}
