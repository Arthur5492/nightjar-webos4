//! Phase 2 of the native FFmpeg-free desktop decoders (`docs/designs/30-native-desktop-decoders.md`):
//! a standalone native H.264 Vulkan Video decode session (`VK_KHR_video_decode_queue` +
//! `VK_KHR_video_decode_h264`) fed by Phase 1's `native_decode` parser/DPB. It proves the
//! zero-copy shape — DPB images plus distinct output images (or coincident DPB output) created
//! `MUTABLE_FORMAT | EXTENDED_USAGE` with `VIDEO_DECODE_DST | SAMPLED` usage, sampled in place
//! by the presenter's Vulkan sampling — and decodes the bundled clip's access units through
//! timeline-semaphore submits on the video queue.
//!
//! The pipeline rung (`stream::pipeline::vk_direct`) opens sessions on the renderer's own
//! device through [`Session::open_on_device`] (the presenter samples the leased images
//! there); [`Session::open`] (a session-owned device) remains for the `#[ignore]` GPU
//! verification test at the bottom of this file. WARNING: that test crashed the HOMEPC (7900 XT,
//! Windows Vulkan) host repeatedly on 2026-12-11 (machine restarts during the run) — do not
//! run it there until the driver is fixed; prefer a Linux RADV host (NUC) for the first run.
//! Unsupported extensions/capabilities are typed
//! [`VkDecodeError::Unsupported`] values with the reason (and, for capability queries, the
//! verbatim caps) in the message — never a silent fall-through to a CPU decoder.

use std::ffi::CStr;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use ash::vk::{self};
use vk::native::{
    StdVideoDecodeH264PictureInfo, StdVideoDecodeH264PictureInfoFlags,
    StdVideoDecodeH264ReferenceInfo, StdVideoDecodeH264ReferenceInfoFlags, StdVideoH264PpsFlags,
    StdVideoH264ScalingLists, StdVideoH264SequenceParameterSet,
    StdVideoH264SequenceParameterSetVui, StdVideoH264SpsFlags, StdVideoH264SpsVuiFlags,
};

use super::dpb::{Dpb, DpbError, RefFrame};
use super::types::{CodecParams, ParseError, PictureInfo, SliceKind};

/// Device extensions the probe requires, in `vk::String` order of the enable list.
const EXTENSIONS: [&CStr; 3] = [
    c"VK_KHR_video_queue",
    c"VK_KHR_video_decode_queue",
    c"VK_KHR_video_decode_h264",
];
/// The two-plane 8-bit 4:2:0 format FFmpeg's Vulkan pictures use and the presenter samples.
pub(super) const PREFERRED_FORMAT: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
/// The two-plane 10-bit 4:2:0 format of the parameters' depth: the same constant FFmpeg's
/// Vulkan pictures use (`vulkan_video::device::picture_format(true, false)`) and the
/// presenter samples as `R16`/`R16G16` planes.
pub(super) const PREFERRED_FORMAT_10BIT: vk::Format =
    vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
/// The two-plane 8-bit 4:4:4 format (`VK_EXT_ycbcr_2plane_444_formats`, folded into
/// Vulkan core and ash 0.38 as `G8_B8R8_2PLANE_444_UNORM`): the same constant FFmpeg's
/// Vulkan pictures use (`vulkan_video::device::picture_format(false, true)`) and the
/// presenter samples as full-resolution `R8`/`R8G8` planes. HEVC/AV1 4:4:4 sessions
/// pick it when the probed profile says 4:4:4; true 3-plane 4:4:4 driver formats are
/// never picked (the presenter has no third plane to sample them through).
pub(super) const PREFERRED_FORMAT_444: vk::Format = vk::Format::G8_B8R8_2PLANE_444_UNORM;
/// The two-plane 10-bit 4:4:4 format (`G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16`, the
/// presenter-side `picture_format(true, true)` constant), sampled as `R16`/`R16G16`.
pub(super) const PREFERRED_FORMAT_444_10BIT: vk::Format =
    vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16;

/// Cap on DPB slots an H.264/AV1 session opens with, below any driver's advertised
/// maximum: distinct output images are `slots + 2`, and the presenter's texture wrap
/// cache holds at most 64 images (`WRAPPED_LIMIT` in `vulkan_video/sample.rs`) with
/// native cache entries never evicted, so 60 slots leave outputs at 62 — strictly
/// below the wrap limit instead of exactly at it.
pub(super) const MAX_DPB_SLOTS: u32 = 60;

/// The session slot count a driver advertising `probe_max` DPB slots permits:
/// at least one, at most [`MAX_DPB_SLOTS`].
pub(super) fn dpb_slot_cap(probe_max: u32) -> u32 {
    probe_max.clamp(1, MAX_DPB_SLOTS)
}

/// Distinct output images a `slots`-slot session creates (`slots + 2`).
pub(super) fn output_image_count(slots: u32) -> u32 {
    slots + 2
}

/// Whether the DPB must be one layered image (`arrayLayers = maxDpbSlots`, one
/// 2D-array view, `baseArrayLayer = slot` per picture resource): exactly
/// FFmpeg's `layered_dpb` decision (`libavcodec/vulkan_decode.c:1046-1048` in
/// master: a dedicated DPB (`DPB_AND_OUTPUT_DISTINCT`) without
/// `VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR`). A coincide-only
/// device never layers (FFmpeg forces `layered_dpb = 0` there).
pub(super) fn layered_dpb_required(
    capability_flags: vk::VideoCapabilityFlagsKHR,
    decode_flags: vk::VideoDecodeCapabilityFlagsKHR,
) -> bool {
    decode_flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT)
        && !capability_flags.contains(vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES)
}

/// `value` rounded up to `alignment` (alignment 0 reads as 1), for sizing the
/// bitstream allocation to `minBitstreamBufferSizeAlignment` (FFmpeg aligns
/// the range the same way, `libavcodec/vulkan_decode.c:461-462`).
pub(super) fn align_up_usize(value: usize, alignment: usize) -> Option<usize> {
    let alignment = alignment.max(1);
    value
        .checked_add(alignment - 1)
        .map(|padded| padded / alignment * alignment)
}

/// Whether the SPS `level_idc` (in `StdVideo` units) exceeds the decoder
/// caps' `codec_max_level_idc` (FFmpeg refuses the same comparison,
/// `libavcodec/vulkan_decode.c:1026-1028`). An unmapped level reports false
/// here: `OwnedStdParams::build` refuses it as `BadParams` instead.
pub(super) fn h264_level_exceeds_caps(level_idc: u32, codec_max_level_idc: u32) -> bool {
    std_level_idc(level_idc).is_some_and(|level| level > codec_max_level_idc)
}

/// The POC-cycle contract the SPS std struct needs: when the cycle length is
/// nonzero, exactly that many `offset_for_ref_frame` entries must ride along
/// (a null/short array with a nonzero cycle is invalid input to the driver).
pub(super) fn poc_offsets_valid(cycle: u32, poc_offsets_len: usize) -> bool {
    cycle == 0 || poc_offsets_len == cycle as usize
}

/// Whether a DPB format's optimal-tiling features carry both video features
/// the setup/reference image is created with (`VIDEO_DECODE_DPB` for the
/// reference slots, `VIDEO_DECODE_OUTPUT` — the DST-side feature — because
/// the setup slot is the reconstruction target; Vulkan has no separate
/// DST format-feature bit).
pub(super) fn dpb_format_features_ok(features: vk::FormatFeatureFlags) -> bool {
    features.contains(
        vk::FormatFeatureFlags::VIDEO_DECODE_DPB_KHR
            | vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR,
    )
}

/// Whether an output format's optimal-tiling features carry the decode
/// output feature every distinct output image is created with.
pub(super) fn output_format_features_ok(features: vk::FormatFeatureFlags) -> bool {
    features.contains(vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR)
}

/// Output image usage with `STORAGE` added when the picked format's features
/// allow it (FFmpeg always sets `VK_IMAGE_USAGE_STORAGE_BIT` on its decode
/// output usage, `libavcodec/vulkan_decode.c:1241-1243`).
pub(super) fn output_usage_with_storage(
    base: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags,
) -> vk::ImageUsageFlags {
    if features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
        base | vk::ImageUsageFlags::STORAGE
    } else {
        base
    }
}

/// Image usage the DPB format probe asks for: `VIDEO_DECODE_DPB` alone.
/// FFmpeg probes its dedicated-DPB format with exactly this usage
/// (`libavcodec/vulkan_decode.c:1050-1051` in master) and creates the DPB
/// images with it (`libavcodec/vulkan_decode.c:1406-1407`); a combined
/// `DPB | DST` query is refused with
/// `ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR` by drivers whose formats support
/// the two usages individually (observed on AMD), so DST support for a DPB
/// image is verified through the format-features query instead (see
/// [`dpb_format_features_ok`]), never through a combined usage query.
pub(super) fn dpb_format_query_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
}

/// Image usage the distinct-output format probe asks for: the decode
/// destination plus the transfer-out and sampled bits the output images are
/// created with and sampled through. Queried separately from the DPB usage
/// (see [`dpb_format_query_usage`]); `STORAGE` joins the output image usage
/// only when the picked format's features allow it
/// ([`output_usage_with_storage`]), never via this query.
pub(super) fn output_format_query_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::SAMPLED
}

/// Image usage the coincident format probe asks for: one image serves as
/// DPB, decode destination, transfer source and sampled picture at once —
/// exactly FFmpeg's non-dedicated probe query
/// (`libavcodec/vulkan_decode.c:1052-1056` in master).
pub(super) fn coincide_format_query_usage() -> vk::ImageUsageFlags {
    dpb_format_query_usage() | output_format_query_usage()
}

/// Whether a format-query failure is the driver's refusal of the requested
/// image usage for this profile: it degrades to "no format for that role"
/// (the role stays unfilled and the mode is refused as unsupported when the
/// role is required), instead of aborting the whole probe. Every other
/// error still surfaces verbatim.
pub(super) fn format_query_usage_not_supported(error: &VkDecodeError) -> bool {
    matches!(
        error,
        VkDecodeError::Vulkan(vk::Result::ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR)
    )
}

/// The first queue family decoding `operation` with a nonzero queue count
/// (a family advertising zero queues can never carry a submit). Pure over
/// the `(flags, operations, queue_count)` triples `queue_families` returns.
pub(super) fn pick_decode_family(
    families: &[(vk::QueueFlags, vk::VideoCodecOperationFlagsKHR, u32)],
    operation: vk::VideoCodecOperationFlagsKHR,
) -> Option<u32> {
    families
        .iter()
        .enumerate()
        .find_map(|(index, &(flags, caps, count))| {
            (count > 0
                && flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR)
                && caps.contains(operation))
            .then_some(index as u32)
        })
}

/// Rounds `coded` UP to the driver's `pictureAccessGranularity` per dimension
/// (granularity 0 reads as 1) and verifies the result lies within the probed
/// coded-extent range, refusing visibly otherwise. The session's
/// `maxCodedExtent`, every picture image extent and every picture resource's
/// `codedExtent` use this rounded extent (see `Session::coded`); the display
/// size (after SPS cropping) is untouched.
fn align_coded_extent(
    coded: &vk::Extent2D,
    granularity: &vk::Extent2D,
    min_coded: &vk::Extent2D,
    max_coded: &vk::Extent2D,
) -> Result<vk::Extent2D> {
    let round_up = |dimension: u32, step: u32| -> Result<u32> {
        let step = step.max(1);
        let padded = dimension
            .checked_add(step - 1)
            .ok_or(VkDecodeError::Overflow)?;
        Ok(padded / step * step)
    };
    let aligned = vk::Extent2D {
        width: round_up(coded.width, granularity.width)?,
        height: round_up(coded.height, granularity.height)?,
    };
    if aligned.width < min_coded.width
        || aligned.height < min_coded.height
        || aligned.width > max_coded.width
        || aligned.height > max_coded.height
    {
        return unsupported(format!(
            "coded extent {}x{} aligned up to the driver's {}x{} granularity is {}x{}, \
             outside its coded extent range {}x{}..{}x{}",
            coded.width,
            coded.height,
            granularity.width.max(1),
            granularity.height.max(1),
            aligned.width,
            aligned.height,
            min_coded.width,
            min_coded.height,
            max_coded.width,
            max_coded.height,
        ));
    }
    Ok(aligned)
}

/// Whether `format` is a 10-bit two-plane format ([`PREFERRED_FORMAT_10BIT`] 4:2:0 or
/// [`PREFERRED_FORMAT_444_10BIT`] 4:4:4): both store 10-bit samples in the high bits of
/// 16-bit words, so the plane-0 staging helpers below treat them alike.
pub(super) fn ten_bit_two_plane_format(format: vk::Format) -> bool {
    format == PREFERRED_FORMAT_10BIT || format == PREFERRED_FORMAT_444_10BIT
}

/// Bytes per luma sample of a two-plane 4:2:0 picture of `format`'s depth (16-bit words,
/// samples in the high bits, for the 10-bit format; bytes for the 8-bit one).
pub(super) fn plane0_bytes_per_sample(format: vk::Format) -> usize {
    if ten_bit_two_plane_format(format) {
        2
    } else {
        1
    }
}

/// The single-plane staging format a copy of plane 0 of a picture of `format`'s depth
/// lands in: `R16_UNORM` for 10-bit, `R8_UNORM` for 8-bit (the plane formats the copy
/// path and the presenter's probe use).
pub(super) fn plane0_staging_format(format: vk::Format) -> vk::Format {
    if ten_bit_two_plane_format(format) {
        vk::Format::R16_UNORM
    } else {
        vk::Format::R8_UNORM
    }
}
/// Per-picture timeline wait, matching the verification gate's bound.
pub(super) const WAIT: Duration = Duration::from_secs(5);

/// Depth of the fully-async decode ring: command buffer + fence + bitstream
/// buffer per slot, so up to this many decode submits may be in flight on the
/// GPU while the CPU acknowledges each submit and moves on. A slot is only
/// re-recorded (or its bitstream buffer overwritten) after its fence has been
/// waited at ring wrap — the single bounded CPU wait left on the submit path.
pub(super) const DECODE_RING_DEPTH: usize = 3;

/// One slot of the async decode ring: everything one in-flight decode submit
/// touches that the next submit must not overwrite until its fence signals —
/// the recorded command buffer, its submission fence, and the mapped
/// bitstream staging buffer the GPU reads while decoding.
pub(super) struct DecodeRingSlot {
    pub(super) commands: vk::CommandBuffer,
    pub(super) fence: vk::Fence,
    pub(super) bitstream_buffer: vk::Buffer,
    pub(super) bitstream_memory: vk::DeviceMemory,
    pub(super) bitstream_mapped: *mut u8,
}

/// Pure in-flight accounting for the async decode ring, shared by the three
/// codec sessions (their submit plumbing mirrors each other): which ring slot
/// the next submit takes, which submits are still outstanding (oldest first,
/// with the slot each used), and how many submits the GPU has *confirmed*
/// complete (their fences signalled, probed non-blockingly at submit entry).
/// `confirmed` is what pipeline stall accounting keys off: a submit returning
/// no longer proves the GPU finished anything.
#[derive(Debug, Default)]
pub(super) struct RingTracker {
    next_slot: usize,
    confirmed: u64,
    outstanding: std::collections::VecDeque<(u64, usize)>,
}

impl RingTracker {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Submits the GPU has confirmed complete so far.
    pub(super) fn confirmed(&self) -> u64 {
        self.confirmed
    }

    /// Submits recorded but not yet fence-confirmed.
    pub(super) fn outstanding_len(&self) -> usize {
        self.outstanding.len()
    }

    /// Whether `Session::drop` must wait on the timeline semaphore or auxiliary fence.
    pub(super) fn drop_should_wait_timeline(signalled: u64) -> bool {
        signalled > 0
    }

    /// The ring slot the next submit takes.
    pub(super) fn next_slot(&self) -> usize {
        self.next_slot
    }

    /// The oldest outstanding `(timeline value, ring slot)`, if any.
    pub(super) fn front(&self) -> Option<(u64, usize)> {
        self.outstanding.front().copied()
    }

    /// The ring slots of every outstanding submit, oldest first (the order
    /// their fences must be probed in).
    pub(super) fn outstanding_slots(&self) -> Vec<usize> {
        self.outstanding.iter().map(|&(_, slot)| slot).collect()
    }

    /// Records one acknowledged submit (its timeline `value` on ring `slot`):
    /// the ring advances to the following slot.
    pub(super) fn record_submit(&mut self, value: u64, slot: usize) {
        self.outstanding.push_back((value, slot));
        self.next_slot = (slot + 1) % DECODE_RING_DEPTH;
    }

    /// Advances the confirmed count over the longest signalled prefix of
    /// `statuses` (one entry per outstanding submit, oldest first): an
    /// un-signalled fence stops the advance even if a later fence already
    /// signalled, because submits on one queue complete in order and anything
    /// past the gap is not yet provably finished. Returns the new count.
    pub(super) fn advance(&mut self, statuses: &[bool]) -> u64 {
        for &signalled in statuses {
            if !signalled {
                break;
            }
            self.outstanding.pop_front();
            self.confirmed += 1;
        }
        self.confirmed
    }
}

/// Allocates the async decode ring on `pool`: `DECODE_RING_DEPTH` command
/// buffers and fences plus one bitstream buffer per slot (slot 0 reuses
/// `legacy_bitstream`, made at open). On any failure every handle allocated
/// here — the legacy bitstream included — is destroyed before the error
/// returns, so the caller retains nothing it cannot account for.
///
/// # Safety
/// `device`/`pool`/`mem_props` must belong together; the returned slots are
/// freed by the owning session's `Drop`.
pub(super) unsafe fn make_decode_ring(
    device: &ash::Device,
    pool: vk::CommandPool,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    bitstream_capacity: usize,
    legacy_bitstream: (vk::Buffer, vk::DeviceMemory, *mut u8),
) -> Result<Vec<DecodeRingSlot>> {
    // SAFETY: Caller guarantees the device/pool/mem_props pairing.
    unsafe {
        let destroy_bitstream = |buffer: vk::Buffer, memory: vk::DeviceMemory, mapped: *mut u8| {
            if !mapped.is_null() {
                device.unmap_memory(memory);
            }
            if buffer != vk::Buffer::null() {
                device.destroy_buffer(buffer, None);
            }
            if memory != vk::DeviceMemory::null() {
                device.free_memory(memory, None);
            }
        };
        let commands = match device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(DECODE_RING_DEPTH as u32),
        ) {
            Ok(buffers) if buffers.len() == DECODE_RING_DEPTH => buffers,
            Ok(_) => {
                let (buffer, memory, mapped) = legacy_bitstream;
                destroy_bitstream(buffer, memory, mapped);
                return Err(VkDecodeError::Unsupported(
                    "the driver allocated fewer command buffers than the decode ring needs".into(),
                ));
            }
            Err(e) => {
                let (buffer, memory, mapped) = legacy_bitstream;
                destroy_bitstream(buffer, memory, mapped);
                return Err(VkDecodeError::Vulkan(e));
            }
        };
        let mut fences: Vec<vk::Fence> = Vec::with_capacity(DECODE_RING_DEPTH);
        let mut failure: Option<VkDecodeError> = None;
        for _ in 0..DECODE_RING_DEPTH {
            match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(fence) => fences.push(fence),
                Err(e) => {
                    failure = Some(VkDecodeError::Vulkan(e));
                    break;
                }
            }
        }
        let mut bitstreams: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)> =
            Vec::with_capacity(DECODE_RING_DEPTH - 1);
        if failure.is_none() {
            for _ in 1..DECODE_RING_DEPTH {
                match make_bitstream_buffer(device, mem_props, bitstream_capacity) {
                    Ok(bitstream) => bitstreams.push(bitstream),
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
            }
        }
        if let Some(error) = failure {
            for (buffer, memory, mapped) in bitstreams {
                destroy_bitstream(buffer, memory, mapped);
            }
            let (buffer, memory, mapped) = legacy_bitstream;
            destroy_bitstream(buffer, memory, mapped);
            for fence in fences {
                device.destroy_fence(fence, None);
            }
            device.free_command_buffers(pool, &commands);
            return Err(error);
        }
        let (buffer0, memory0, mapped0) = legacy_bitstream;
        let mut slots = Vec::with_capacity(DECODE_RING_DEPTH);
        slots.push(DecodeRingSlot {
            commands: commands[0],
            fence: fences[0],
            bitstream_buffer: buffer0,
            bitstream_memory: memory0,
            bitstream_mapped: mapped0,
        });
        for index in 1..DECODE_RING_DEPTH {
            let (buffer, memory, mapped) = bitstreams[index - 1];
            slots.push(DecodeRingSlot {
                commands: commands[index],
                fence: fences[index],
                bitstream_buffer: buffer,
                bitstream_memory: memory,
                bitstream_mapped: mapped,
            });
        }
        Ok(slots)
    }
}

/// Why a Vulkan Video session could not be opened or a picture could not be decoded.
#[derive(Debug)]
pub enum VkDecodeError {
    /// The loader, device, extension set or capability flags do not offer this session; the
    /// message names what is missing (capability lines are logged verbatim by the probe).
    Unsupported(String),
    /// A Vulkan call failed.
    Vulkan(vk::Result),
    /// The access unit did not parse (Phase 1 parser).
    Parse(ParseError),
    /// The software DPB could not place the picture.
    Dpb(DpbError),
    /// Session parameters this phase refuses (non-H.264, not 8-/10-bit 4:2:0).
    BadParams(&'static str),
    /// The picture's parameter-set identity differs from the session's open-time
    /// set (new SPS/PPS ids, or new contents under the same ids): a fresh session
    /// would accept this picture. Kept distinct from [`Self::BadParams`] so the
    /// pipeline can classify a rebuild without matching on the message text;
    /// the Display text is the same refusal wording `BadParams` carried.
    ParameterChange(&'static str),
    /// Every output image is leased to a presenter-held picture: decoding this access unit
    /// would overwrite a picture still on screen, so the caller drops it and retries with the
    /// next one (the pipeline's replaced-count semantics). Nothing was decoded or marked in
    /// the DPB.
    PipelineFull,
    /// The timeline semaphore did not reach the picture's value within [`WAIT`].
    Timeout,
    /// The submission fence did not signal within [`WAIT`] (the GPU work itself stalled).
    FenceTimeout,
    /// A size computation overflowed.
    Overflow,
    /// The DPB's protected allocation found no safe victim for the current
    /// picture (every slot is a listed, long-term or MMCO-named reference, or
    /// the pool is pinned): `apply_picture` refused with `Exhausted` before
    /// mutating anything, so this is fatal to the session (the pipeline falls
    /// back visibly) and is returned before any DPB mutation or GPU submit;
    /// see `apply_picture_guarded`.
    ReferenceEvicted,
}

impl fmt::Display for VkDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "unsupported: {why}"),
            Self::Vulkan(result) => write!(f, "Vulkan call failed: {result}"),
            Self::Parse(error) => write!(f, "access unit parse failed: {error}"),
            Self::Dpb(error) => write!(f, "DPB placement failed: {error}"),
            Self::BadParams(why) | Self::ParameterChange(why) => {
                write!(f, "session parameters refused: {why}")
            }
            Self::PipelineFull => {
                write!(f, "every output image is leased to a shown picture")
            }
            Self::Timeout => write!(f, "timeline semaphore wait timed out after {WAIT:?}"),
            Self::FenceTimeout => write!(f, "submission fence wait timed out after {WAIT:?}"),
            Self::Overflow => write!(f, "size computation overflowed"),
            Self::ReferenceEvicted => write!(
                f,
                "DPB allocation has no safe victim for the current picture \
                 (refusing before any mutation or submission)"
            ),
        }
    }
}

impl std::error::Error for VkDecodeError {}

impl From<vk::Result> for VkDecodeError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

impl From<ParseError> for VkDecodeError {
    fn from(error: ParseError) -> Self {
        Self::Parse(error)
    }
}

impl From<DpbError> for VkDecodeError {
    fn from(error: DpbError) -> Self {
        Self::Dpb(error)
    }
}

type Result<T> = std::result::Result<T, VkDecodeError>;

pub(super) fn unsupported<T>(why: impl Into<String>) -> Result<T> {
    Err(VkDecodeError::Unsupported(why.into()))
}

/// The session parameters every open checks first: H.264, 8- or 10-bit 4:2:0 at one depth
/// for luma and chroma, the SPS/PPS ids the session parameters carry, the coded extent the
/// picture pools are made at, and the frame-number width the software DPB is sized with.
fn open_params(params: &CodecParams) -> Result<(u8, u8, vk::Extent2D, u32)> {
    if params.codec != super::types::Codec::H264 {
        return Err(VkDecodeError::BadParams(
            "only H.264 sessions open in Phase 2",
        ));
    }
    let depth_ok = matches!(
        (params.bit_depth_luma, params.bit_depth_chroma),
        (8, 8) | (10, 10)
    );
    if params.chroma_format_idc != 1 || !depth_ok {
        return Err(VkDecodeError::BadParams(
            "only 8- or 10-bit 4:2:0 H.264 opens in Phase 2 \
             (one depth for luma and chroma; other depths and chroma are refused here)",
        ));
    }
    let h264 = params.h264.as_ref().ok_or(VkDecodeError::BadParams(
        "H.264 session parameters are missing",
    ))?;
    // The picture info this session builds carries no field flags (a progressive
    // frame picture has both clear), so field-coded streams are refused visibly
    // rather than decoded with frame semantics.
    if !h264.frame_mbs_only_flag || h264.mb_adaptive_frame_field_flag {
        return Err(VkDecodeError::BadParams(
            "only progressive frame H.264 opens in Phase 2 (field/MBAFF coding is refused)",
        ));
    }
    Ok((
        h264.sps_id,
        h264.pps_id,
        vk::Extent2D {
            width: params.coded_width,
            height: params.coded_height,
        },
        u32::from(h264.log2_max_frame_num_minus4),
    ))
}

/// Whether decoded pictures land in their own images (`Distinct`) or in their DPB slot image
/// (`Coincide`, `VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// `dstPictureResource` is a separate output image; the DPB slot holds the reference copy.
    Distinct,
    /// `dstPictureResource` is the picture's DPB slot image itself.
    Coincide,
}

impl fmt::Display for OutputMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Distinct => write!(f, "distinct output images"),
            Self::Coincide => write!(f, "DPB-and-output coincide"),
        }
    }
}

/// Who owns the Vulkan instance and logical device a [`Session`] decodes on: its own
/// (created by [`Session::open`], destroyed in `Drop`) or the caller's renderer device
/// (shared via [`Session::open_on_device`], never destroyed by the session).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeviceOwnership {
    /// The session created the instance and device and destroys both in `Drop`.
    Owned,
    /// The caller lent its instance and device; the session destroys neither.
    Shared,
}

impl DeviceOwnership {
    /// Whether dropping a session destroys the instance and logical device.
    pub(super) fn destroys_instance_device(self) -> bool {
        matches!(self, Self::Owned)
    }
}

/// A Vulkan instance/device pair lent to [`Session::open_on_device`] — the SDL renderer's
/// device, so the session's pictures can be sampled by the presenter on that same device.
/// The handles are clones of the caller's wrappers (both are handle wrappers whose clone
/// does not take ownership); the caller keeps the originals alive for the session's life.
/// The device must have been created with the video extensions in [`EXTENSIONS`] plus the
/// timeline-semaphore and synchronization2 features the session submits with, and with a
/// queue in its H.264 decode family; `open_on_device` refuses visibly otherwise. Submits
/// on a shared device take `queue_lock` (the renderer's SDL queue mutex, null for none),
/// as every other submitter on that device does.
#[derive(Clone)]
pub struct SharedDevice {
    /// The instance the physical device belongs to.
    pub instance: ash::Instance,
    /// The logical device to create the video session and picture images on.
    pub device: ash::Device,
    /// The physical device of `instance`/`device`.
    pub physical_device: vk::PhysicalDevice,
    /// The decode queue family to use, when the caller already knows it; the session
    /// probes the family itself and refuses when this disagrees with the probe.
    pub video_queue_family: Option<u32>,
    /// The copy queue family to use, when the caller has a preference; otherwise the
    /// session picks the first graphics/transfer family (or the decode family).
    pub copy_queue_family: Option<u32>,
    /// The SDL mutex held around every queue submit on the shared device, as a raw
    /// `*mut SDL_Mutex`; null when the device has no such lock (an owned session).
    pub queue_lock: *mut std::ffi::c_void,
    /// The `vkGetInstanceProcAddr` the lender's instance was loaded with (SDL's, for a
    /// renderer device): the session loads its instance-level video entry points
    /// through it, as an owned open loads them through its entry's static fn.
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

/// Monotonic session generation: bumped per [`Session::open`], stamped on every
/// [`OutputLease`] so a presenter can tell a stale picture of a dead session from a live one.
static SESSION_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_session_generation() -> u64 {
    SESSION_GENERATION.fetch_add(1, Ordering::AcqRel) + 1
}

/// Last-owner destructor for a session's logical device (and, for an owned session, its
/// instance and loader entry). Output slots and the timeline semaphore each hold an `Arc`
/// clone, so the device outlives the [`Session`] whenever a presenter still holds a leased
/// picture: the session drops its own `Arc` at teardown, but `vkDestroyDevice` runs only
/// when the last slot/semaphore guard drops — never under a live lease. A shared device
/// ([`DeviceOwnership::Shared`]) is never destroyed here; the lender (the SDL renderer)
/// owns it and destroys it itself. Field drops run after this `Drop` body, so the loader
/// `Entry` (whose unload could unmap the entry points `destroy_device` calls through) is
/// released last.
pub(super) struct DeviceGuard {
    /// Held for its lifetime only: dropping it unloads the Vulkan loader, which must
    /// outlive `destroy_device` in the `Drop` body below (fields drop after the body).
    #[allow(dead_code)]
    entry: Option<ash::Entry>,
    instance: Option<ash::Instance>,
    device: ash::Device,
    ownership: DeviceOwnership,
    /// The owned open's validation messenger, when `NIGHTJAR_VK_VALIDATION=1`
    /// installed one; destroyed in the `Drop` body before the instance.
    validation: Option<ValidationDiagnostic>,
}

impl DeviceGuard {
    pub(super) fn new(
        entry: Option<ash::Entry>,
        instance: Option<ash::Instance>,
        device: ash::Device,
        ownership: DeviceOwnership,
        validation: Option<ValidationDiagnostic>,
    ) -> Self {
        Self {
            entry,
            instance,
            device,
            ownership,
            validation,
        }
    }

    pub(super) fn handle(&self) -> vk::Device {
        self.device.handle()
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        // The messenger must die before its instance (and before the device
        // destroy below); a shared guard never carries one.
        if let Some(mut diagnostic) = self.validation.take() {
            // SAFETY: the instance is still alive in this body.
            unsafe {
                diagnostic.destroy();
            }
        }
        if self.ownership.destroys_instance_device() {
            // SAFETY: this guard is the device's last owner (every slot/semaphore
            // destructor that needs the device holds an `Arc` clone and has already
            // run), and `entry`/`instance` are still alive as fields.
            unsafe {
                self.device.destroy_device(None);
                if let Some(instance) = &self.instance {
                    instance.destroy_instance(None);
                }
            }
        }
    }
}

/// Last-owner destructor for a session's timeline semaphore: every output slot of the
/// session shares one `Arc` clone, so the semaphore is destroyed exactly once, after the
/// last output image that could still be sampled against it is gone, and while the
/// [`DeviceGuard`] it holds keeps the device alive for the destroy call.
pub(super) struct SemaphoreGuard {
    semaphore: vk::Semaphore,
    device_guard: Arc<DeviceGuard>,
}

impl SemaphoreGuard {
    pub(super) fn new(semaphore: vk::Semaphore, device_guard: Arc<DeviceGuard>) -> Self {
        Self {
            semaphore,
            device_guard,
        }
    }

    pub(super) fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Drop for SemaphoreGuard {
    fn drop(&mut self) {
        if self.semaphore != vk::Semaphore::null() {
            // SAFETY: the semaphore was created on `device_guard`'s device, which the
            // guard's `Arc` keeps alive until after this body; runs exactly once.
            unsafe {
                self.device_guard
                    .device
                    .destroy_semaphore(self.semaphore, None);
            }
        }
    }
}

/// A mutex-guarded free list: the decode thread takes slots under `&mut Session`, while a
/// lease drops on whichever thread last releases the picture (usually the presenter), so
/// the return path needs interior mutability. Generic over the slot type so the
/// take/return/exhaustion logic is host-testable with dummy slots.
pub(super) struct FreeList<T> {
    free: Mutex<Vec<T>>,
}

impl<T> FreeList<T> {
    pub(super) fn new(items: Vec<T>) -> Self {
        Self {
            free: Mutex::new(items),
        }
    }

    fn lock_free(&self) -> MutexGuard<'_, Vec<T>> {
        self.free
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Pops one free slot, or `None` when the pool is exhausted (every slot leased).
    pub(super) fn take(&self) -> Option<T> {
        self.lock_free().pop()
    }

    /// Returns one slot to the pool.
    pub(super) fn give_back(&self, item: T) {
        self.lock_free().push(item);
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.lock_free().len()
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.lock_free().is_empty()
    }

    /// Drops every currently-free slot (leased slots are not in the list and survive).
    pub(super) fn clear(&self) {
        let items = std::mem::take(&mut *self.lock_free());
        drop(items);
    }
}

/// The output-slot pool every Vulkan codec session shares: free slots are
/// `Arc<PictureSlot>`s. A taken slot is owned by the picture's lease; dropping the lease
/// returns it here. The pool itself is shared by `Arc` between the session and every
/// lease it has handed out, so it (and the slots in it) outlive the session when a
/// presenter still holds a picture.
pub(super) type SlotPool = FreeList<Arc<PictureSlot>>;

/// A presenter's lease on one output image: while a lease of an image is alive the decode
/// side never reuses that image, so a picture on screen cannot be overwritten under it.
/// Dropping the lease returns its slot to the session's [`SlotPool`] (which may then
/// destroy the slot if the session itself is already gone). The semaphore is the session
/// timeline semaphore held by the slot's [`SemaphoreGuard`] and `semaphore_value` the
/// value its decode submit signalled (already waited on by the decode side).
pub struct OutputLease {
    /// The owned output slot this lease holds out of the pool; taken back on drop so
    /// `Drop` can return it to `pool`. `None` only while that drop is running.
    slot: Option<Arc<PictureSlot>>,
    /// The pool `slot` returns to on drop, shared by `Arc` so it outlives the session
    /// whenever a lease does: a lease dropped after its session pushes the slot into a
    /// pool nobody will take from again, and the slot is destroyed when the pool's last
    /// `Arc` (this lease's, dropped right after the push) goes away.
    pool: Arc<SlotPool>,
    semaphore_value: u64,
    queue_family: u32,
    format: vk::Format,
    generation: u64,
}

impl OutputLease {
    /// Mints a lease on one pooled output slot (already taken from `pool` by the caller):
    /// the sibling codec sessions (`vk_decode_hevc`/`vk_decode_av1`) decode into their own
    /// pools on the same lease contract, so the presenter cannot tell the codecs' pictures
    /// apart beyond the format stamp.
    pub(super) fn new(
        slot: Arc<PictureSlot>,
        semaphore_value: u64,
        queue_family: u32,
        format: vk::Format,
        generation: u64,
        pool: Arc<SlotPool>,
    ) -> Self {
        Self {
            slot: Some(slot),
            pool,
            semaphore_value,
            queue_family,
            format,
            generation,
        }
    }

    /// The leased output image (its pixels are final at `semaphore_value`).
    pub fn image(&self) -> vk::Image {
        self.slot
            .as_ref()
            .map_or(vk::Image::null(), |slot| slot.image)
    }

    /// The session timeline semaphore signalling this picture (owned by the slot's
    /// [`SemaphoreGuard`], so it stays alive for exactly as long as the picture can be
    /// sampled).
    pub fn semaphore(&self) -> vk::Semaphore {
        self.slot
            .as_ref()
            .and_then(|slot| slot.semaphore_guard.as_ref())
            .map_or(vk::Semaphore::null(), |guard| guard.semaphore())
    }

    /// The timeline value this picture's decode submit signalled.
    pub fn semaphore_value(&self) -> u64 {
        self.semaphore_value
    }

    /// The decode queue family of the producing session.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The Vulkan sharing mode the leased output image was created with
    /// (`CONCURRENT` when decode and consumer queue families differ, `EXCLUSIVE`
    /// when every consumer shares the decode family).
    pub fn sharing_mode(&self) -> vk::SharingMode {
        self.slot
            .as_ref()
            .map_or(vk::SharingMode::EXCLUSIVE, |slot| slot.sharing_mode)
    }

    /// Whether `queue_family` may access the leased output image without a
    /// queue-family ownership transfer: either it is the producing decode family,
    /// or the image was created `CONCURRENT` listing `queue_family`.
    pub fn shared_with(&self, queue_family: u32) -> bool {
        self.queue_family == queue_family
            || self.slot.as_ref().is_some_and(|slot| {
                slot.sharing_mode == vk::SharingMode::CONCURRENT
                    && slot.shared_families.contains(&queue_family)
            })
    }

    /// The whole-picture format of the leased image.
    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// The generation of the session that decoded this picture.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The logical device the leased image and semaphore belong to (the slot's
    /// [`DeviceGuard`]'s device): a presenter may sample the picture only when this is
    /// its own device (images cannot cross devices).
    pub fn device(&self) -> vk::Device {
        self.slot
            .as_ref()
            .map_or(vk::Device::null(), |slot| slot.device_guard.handle())
    }

    /// The owned slot behind this lease, for presenters caching per-image resources
    /// (SDL textures keyed by image): holding the slot keeps image/memory/semaphore
    /// alive without holding the lease itself — pool return stays driven by this
    /// lease's `Drop`, so a cached entry never starves the session's output pool.
    pub fn slot_handle(&self) -> Option<Arc<PictureSlot>> {
        self.slot.clone()
    }
}

impl fmt::Debug for OutputLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputLease")
            .field("image", &self.image())
            .field("semaphore_value", &self.semaphore_value)
            .field("queue_family", &self.queue_family)
            .field("format", &self.format.as_raw())
            .field("generation", &self.generation)
            .field("device", &self.device())
            .finish()
    }
}

impl Drop for OutputLease {
    fn drop(&mut self) {
        // Return the slot to the pool: if the session is alive it becomes the next
        // decode target once taken again; if the session is gone the push is the
        // slot's last keep-alive and it is destroyed when this lease's own `pool`
        // `Arc` drops right after this body.
        if let Some(slot) = self.slot.take() {
            self.pool.give_back(slot);
        }
    }
}

/// Inserts `info` through the DPB's protected allocation, mapping its
/// no-safe-victim outcome to this session's fatal reference-eviction refusal:
/// `Dpb::apply_picture` protects every slot in `info`'s spec reference lists,
/// every long-term slot and every MMCO-named slot, evicts transient-first, and
/// returns `DpbError::Exhausted` without mutating the DPB when no safe victim
/// exists. Exhausted surfaces as [`VkDecodeError::ReferenceEvicted`] (fatal:
/// the pipeline falls back visibly, and nothing is submitted); any other DPB
/// error keeps its `Dpb` variant. Pure bookkeeping, no GPU work. (Mirrors the
/// D3D12 session's `apply_picture_guarded`.)
fn apply_picture_guarded(dpb: &mut Dpb, info: &PictureInfo) -> Result<usize> {
    dpb.apply_picture(info).map_err(|error| {
        if error == DpbError::Exhausted {
            VkDecodeError::ReferenceEvicted
        } else {
            VkDecodeError::from(error)
        }
    })
}

/// The reference slots bound at `vkCmdBeginVideoCodingKHR`: the decode's active
/// references plus, unless the reconstructed picture's DPB slot is already active,
/// that slot bound inactive (`slotIndex` -1) so its resource is in the coding scope
/// before the decode activates it inside the scope. FFmpeg binds the
/// reconstructed picture exactly this way (`libavcodec/vulkan_decode.c:466-478`
/// in master: the current picture's ref slot copied with `slotIndex = -1` and
/// appended) and — crucially — keeps the copy's codec DPB-slot-info `pNext`
/// chain (`libavcodec/vulkan_h264.c:146-152`, `ref_slot.pNext = vkh264_ref`;
/// the setup slot carrying the same chain is `vulkan_h264.c:492`). The chain
/// is therefore never nulled here: an inactive entry presents the same valid
/// chain as the setup entry, exactly as FFmpeg submits it. The active list
/// itself is unchanged: an already-active setup slot is not duplicated.
pub(super) fn begin_reference_slots<'a>(
    reference_slots: &[vk::VideoReferenceSlotInfoKHR<'a>],
    setup_slot: vk::VideoReferenceSlotInfoKHR<'a>,
) -> Vec<vk::VideoReferenceSlotInfoKHR<'a>> {
    let mut slots = reference_slots.to_vec();
    if !slots
        .iter()
        .any(|slot| slot.slot_index == setup_slot.slot_index)
    {
        let mut inactive = setup_slot;
        inactive.slot_index = -1;
        slots.push(inactive);
    }
    slots
}

/// All active DPB reference pictures submitted in `pReferenceSlots` for `info`:
/// an IDR clears the DPB and binds no prior references, while any non-IDR
/// binds every live short- and long-term reference slot regardless of
/// `num_ref_idx_l0/l1_active`, because `ref_pic_list_modification` (Moonlight
/// RFI / LTR) can select any retained DPB slot.
fn active_h264_references(dpb: &Dpb, info: &PictureInfo) -> Vec<RefFrame> {
    if info.is_idr {
        Vec::new()
    } else {
        dpb.references().collect()
    }
}

/// Builds `StdVideoDecodeH264ReferenceInfo` for one active DPB reference slot:
/// per Vulkan Video H.264, `FrameNum` carries `long_term_frame_idx` for long-term
/// references and `frame_num` for short-term references.
fn build_h264_reference_info(
    reference: &RefFrame,
    delta_poc_bottom: i32,
) -> StdVideoDecodeH264ReferenceInfo {
    build_setup_reference_info(
        reference.long_term_frame_idx.unwrap_or(reference.frame_num),
        reference.poc,
        delta_poc_bottom,
        reference.long_term_frame_idx.is_some(),
    )
}

/// Builds `StdVideoDecodeH264ReferenceInfo` for `pSetupReferenceSlot` from the
/// allocated DPB slot `slot_index` (not `frame_num` lookup, which breaks across
/// MMCO op 5 frame_num reset or stale-frame aliasing).
fn build_h264_setup_reference_info(
    dpb: &Dpb,
    slot_index: usize,
    info: &PictureInfo,
) -> StdVideoDecodeH264ReferenceInfo {
    let lt_idx = info
        .is_reference
        .then(|| dpb.slot_long_term_frame_idx(slot_index))
        .flatten();
    build_setup_reference_info(
        lt_idx.unwrap_or(info.frame_num),
        info.poc,
        info.delta_poc_bottom,
        lt_idx.is_some(),
    )
}

/// Whether `params` is exactly the parameter set a session opened with. Full
/// structural equality (dimensions, cropping, depths, scaling lists, VUI, …),
/// not just the SPS/PPS ids: a same-id parameter-set change must refuse visibly
/// instead of decoding against the stale session parameters.
fn same_opened_params(opened: &CodecParams, params: &CodecParams) -> bool {
    opened == params
}

/// Whether the owned-open validation diagnostic is requested:
/// `NIGHTJAR_VK_VALIDATION=1` only, so the default path is unchanged.
fn vk_validation_requested() -> bool {
    std::env::var("NIGHTJAR_VK_VALIDATION").as_deref() == Ok("1")
}

/// Whether `VK_EXT_debug_utils` is both requested and listed by the loader, so an
/// owned open may enable it on its instance.
pub(super) fn vk_validation_extension_listed(entry: &ash::Entry) -> bool {
    // SAFETY: plain loader enumeration on a loaded entry.
    unsafe {
        vk_validation_requested()
            && entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default()
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::debug_utils::NAME))
    }
}

/// Prints one validation message to stderr (flushed, so a host crash keeps the
/// trail in a redirected log) and lets validation continue.
unsafe extern "system" fn vk_validation_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    // SAFETY: `data`/`p_message` are valid for the callback's duration per the
    // `VK_EXT_debug_utils` contract; nulls degrade to a placeholder message.
    unsafe {
        let message = if data.is_null() || (*data).p_message.is_null() {
            "<null validation message>".to_string()
        } else {
            CStr::from_ptr((*data).p_message)
                .to_string_lossy()
                .into_owned()
        };
        eprintln!(
            "nightjar vk_decode validation: severity=0x{:x} types=0x{:x} {message}",
            severity.as_raw(),
            types.as_raw()
        );
        use std::io::Write as _;
        let _ = std::io::stderr().flush();
    }
    vk::FALSE
}

/// An owned instance's validation debug messenger, installed only when
/// `NIGHTJAR_VK_VALIDATION=1` and the loader lists `VK_EXT_debug_utils`.
/// Destroyed (in `Drop`, or explicitly via `destroy_instance_with_validation`)
/// before its instance; shared opens never create one.
pub(super) struct ValidationDiagnostic {
    utils: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

impl ValidationDiagnostic {
    /// # Safety
    /// `entry`/`instance` must be a live instance created from `entry` with
    /// `VK_EXT_debug_utils` enabled.
    pub(super) unsafe fn install(entry: &ash::Entry, instance: &ash::Instance) -> Option<Self> {
        // SAFETY: Caller guarantees the live enabled instance.
        unsafe {
            let utils = ash::ext::debug_utils::Instance::new(entry, instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vk_validation_callback));
            match utils.create_debug_utils_messenger(&info, None) {
                Ok(messenger) => Some(Self { utils, messenger }),
                Err(e) => {
                    eprintln!(
                        "nightjar vk_decode validation: cannot install the debug messenger \
                         ({e}); continuing without it"
                    );
                    None
                }
            }
        }
    }

    /// Destroys the messenger exactly once; a no-op after the first call.
    ///
    /// # Safety
    /// The owning instance must still be alive.
    pub(super) unsafe fn destroy(&mut self) {
        if self.messenger != vk::DebugUtilsMessengerEXT::null() {
            // SAFETY: Caller guarantees the instance is alive.
            unsafe {
                self.utils
                    .destroy_debug_utils_messenger(self.messenger, None);
            }
            self.messenger = vk::DebugUtilsMessengerEXT::null();
        }
    }
}

impl Drop for ValidationDiagnostic {
    fn drop(&mut self) {
        // SAFETY: every owned-open teardown destroys the instance only after
        // taking (and explicitly destroying) this diagnostic, so a diagnostic
        // reaching `Drop` still has a live instance; after an explicit destroy
        // this is a no-op.
        unsafe {
            self.destroy();
        }
    }
}

/// Destroys an owned instance after its validation diagnostic, when one is
/// installed, so the messenger never outlives its instance.
pub(super) fn destroy_instance_with_validation(
    instance: &ash::Instance,
    validation: &mut Option<ValidationDiagnostic>,
) {
    if let Some(mut diagnostic) = validation.take() {
        // SAFETY: the instance is still alive here.
        unsafe {
            diagnostic.destroy();
        }
    }
    // SAFETY: plain Vulkan call on a live instance made by the caller.
    unsafe {
        instance.destroy_instance(None);
    }
}

/// The handles an open has built after its video session exists, handed to
/// [`Session`] once every creation succeeded (see [`SessionOpenGuard::disarm`]).
pub(super) struct SessionOpenParts {
    pub(super) validation: Option<ValidationDiagnostic>,
    pub(super) session_memory: Vec<vk::DeviceMemory>,
    pub(super) semaphore: vk::Semaphore,
    pub(super) pool: vk::CommandPool,
    pub(super) commands: vk::CommandBuffer,
    pub(super) copy_pool: vk::CommandPool,
    pub(super) copy_commands: vk::CommandBuffer,
    pub(super) fence: vk::Fence,
    pub(super) bitstream_buffer: vk::Buffer,
    pub(super) bitstream_memory: vk::DeviceMemory,
    pub(super) bitstream_mapped: *mut u8,
}

/// RAII teardown for the open segment between "video session exists" and
/// "Session constructed": it owns the video session and parameters, their bound
/// memory, and every queue object created after them (timeline semaphore,
/// command pools/buffers, fence, bitstream staging buffer), plus the device and
/// instance for an owned open. While armed, dropping it — on any early return
/// or panic — destroys exactly the handles recorded so far, in reverse creation
/// order. [`SessionOpenGuard::disarm`] transfers ownership to the caller (the
/// `Session` being built, whose own `Drop` then owns teardown) and makes the
/// guard's later drop a no-op, so nothing is ever destroyed twice.
pub(super) struct SessionOpenGuard {
    device: ash::Device,
    video_queue: ash::khr::video_queue::DeviceFn,
    instance: ash::Instance,
    validation: Option<ValidationDiagnostic>,
    owned: bool,
    armed: bool,
    video_session: vk::VideoSessionKHR,
    session_parameters: vk::VideoSessionParametersKHR,
    session_memory: Vec<vk::DeviceMemory>,
    semaphore: vk::Semaphore,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_commands: vk::CommandBuffer,
    fence: vk::Fence,
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
}

impl SessionOpenGuard {
    // Mirrors the guard's initial handles one-to-one; a params struct would only hide them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &ash::Device,
        video_queue: &ash::khr::video_queue::DeviceFn,
        instance: &ash::Instance,
        validation: Option<ValidationDiagnostic>,
        owned: bool,
        video_session: vk::VideoSessionKHR,
        session_parameters: vk::VideoSessionParametersKHR,
        session_memory: Vec<vk::DeviceMemory>,
    ) -> Self {
        Self {
            device: device.clone(),
            video_queue: video_queue.clone(),
            instance: instance.clone(),
            validation,
            owned,
            armed: true,
            video_session,
            session_parameters,
            session_memory,
            semaphore: vk::Semaphore::null(),
            pool: vk::CommandPool::null(),
            commands: vk::CommandBuffer::null(),
            copy_pool: vk::CommandPool::null(),
            copy_commands: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            bitstream_buffer: vk::Buffer::null(),
            bitstream_memory: vk::DeviceMemory::null(),
            bitstream_mapped: ptr::null_mut(),
        }
    }

    /// Records a created handle. Handles start null, so a failure before the
    /// next record never destroys (or double-destroys) anything.
    pub(super) fn record_semaphore(&mut self, semaphore: vk::Semaphore) {
        self.semaphore = semaphore;
    }

    pub(super) fn record_pool(&mut self, pool: vk::CommandPool) {
        self.pool = pool;
    }

    pub(super) fn record_commands(&mut self, commands: vk::CommandBuffer) {
        self.commands = commands;
    }

    pub(super) fn record_copy_pool(&mut self, copy_pool: vk::CommandPool) {
        self.copy_pool = copy_pool;
    }

    pub(super) fn record_copy_commands(&mut self, copy_commands: vk::CommandBuffer) {
        self.copy_commands = copy_commands;
    }

    pub(super) fn record_fence(&mut self, fence: vk::Fence) {
        self.fence = fence;
    }

    pub(super) fn record_bitstream(
        &mut self,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u8,
    ) {
        self.bitstream_buffer = buffer;
        self.bitstream_memory = memory;
        self.bitstream_mapped = mapped;
    }

    /// Transfers every recorded handle to the caller and disarms the guard:
    /// its subsequent drop destroys nothing (the `Session` under construction
    /// owns teardown from here, via its own `Drop` and guards).
    pub(super) fn disarm(&mut self) -> SessionOpenParts {
        self.armed = false;
        SessionOpenParts {
            validation: self.validation.take(),
            session_memory: std::mem::take(&mut self.session_memory),
            semaphore: std::mem::replace(&mut self.semaphore, vk::Semaphore::null()),
            pool: std::mem::replace(&mut self.pool, vk::CommandPool::null()),
            commands: std::mem::replace(&mut self.commands, vk::CommandBuffer::null()),
            copy_pool: std::mem::replace(&mut self.copy_pool, vk::CommandPool::null()),
            copy_commands: std::mem::replace(&mut self.copy_commands, vk::CommandBuffer::null()),
            fence: std::mem::replace(&mut self.fence, vk::Fence::null()),
            bitstream_buffer: std::mem::replace(&mut self.bitstream_buffer, vk::Buffer::null()),
            bitstream_memory: std::mem::replace(
                &mut self.bitstream_memory,
                vk::DeviceMemory::null(),
            ),
            bitstream_mapped: std::mem::replace(&mut self.bitstream_mapped, ptr::null_mut()),
        }
    }
}

impl Drop for SessionOpenGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: every non-null handle was created on `device` by this open
        // and is recorded exactly once; destruction runs in reverse creation
        // order, each handle at most once (nulls are skipped).
        unsafe {
            if !self.bitstream_mapped.is_null() {
                self.device.unmap_memory(self.bitstream_memory);
            }
            if self.bitstream_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.bitstream_buffer, None);
            }
            if self.bitstream_memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.bitstream_memory, None);
            }
            if self.fence != vk::Fence::null() {
                self.device.destroy_fence(self.fence, None);
            }
            if self.copy_commands != vk::CommandBuffer::null()
                && self.copy_pool != vk::CommandPool::null()
            {
                self.device
                    .free_command_buffers(self.copy_pool, &[self.copy_commands]);
            }
            if self.copy_pool != vk::CommandPool::null() && self.copy_pool != self.pool {
                self.device.destroy_command_pool(self.copy_pool, None);
            }
            if self.commands != vk::CommandBuffer::null() && self.pool != vk::CommandPool::null() {
                self.device
                    .free_command_buffers(self.pool, &[self.commands]);
            }
            if self.pool != vk::CommandPool::null() {
                self.device.destroy_command_pool(self.pool, None);
            }
            if self.semaphore != vk::Semaphore::null() {
                self.device.destroy_semaphore(self.semaphore, None);
            }
            if self.session_parameters != vk::VideoSessionParametersKHR::null() {
                (self.video_queue.destroy_video_session_parameters_khr)(
                    self.device.handle(),
                    self.session_parameters,
                    ptr::null(),
                );
            }
            if self.video_session != vk::VideoSessionKHR::null() {
                (self.video_queue.destroy_video_session_khr)(
                    self.device.handle(),
                    self.video_session,
                    ptr::null(),
                );
            }
            for memory in &self.session_memory {
                self.device.free_memory(*memory, None);
            }
            if self.owned {
                self.device.destroy_device(None);
                destroy_instance_with_validation(&self.instance, &mut self.validation);
            }
        }
    }
}

/// One decoded picture: its DPB `slot` (reference bookkeeping) and the leased output image
/// holding its pixels. `semaphore_value` duplicates `lease.semaphore_value()` for the
/// verification readback path; `output_image` duplicates `lease.image()`.
#[derive(Clone, Debug)]
pub struct DecodedPicture {
    pub slot: usize,
    pub output_image: vk::Image,
    pub semaphore_value: u64,
    pub lease: Arc<OutputLease>,
}

/// One DPB or output image with its memory and its whole-picture binding view, owning its
/// Vulkan handles: dropping the slot destroys view, image and memory on its
/// [`DeviceGuard`]'s device (which the guard's `Arc` keeps alive until after this body).
/// DPB slots are session-owned (`semaphore_guard: None`, destroyed with the session);
/// output slots carry the session timeline semaphore's guard and are owned by the
/// [`SlotPool`]/[`OutputLease`] chain, so an output image is destroyed only after its
/// last lease — never by `Session::drop` under a presenter. The type is `pub`
/// because [`OutputLease::slot_handle`] hands it to presenters as a keep-alive
/// token (its fields stay `pub(super)` internal handles).
pub struct PictureSlot {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    pub(super) semaphore_guard: Option<Arc<SemaphoreGuard>>,
    pub(super) device_guard: Arc<DeviceGuard>,
    pub(super) sharing_mode: vk::SharingMode,
    pub(super) shared_families: Arc<[u32]>,
}

impl Drop for PictureSlot {
    fn drop(&mut self) {
        // SAFETY: the handles were created on `device_guard`'s device, which this
        // slot's `Arc` keeps alive across the destroys; a null handle was never
        // created (or is a test dummy) and is skipped.
        unsafe {
            let device = &self.device_guard.device;
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

/// The SPS/PPS session data in Vulkan's `Std*` shapes, owned stably behind a `Box` so the
/// raw pointers inside the structs (scaling lists, POC offsets, VUI) stay valid for the
/// session's life. Pointers are fixed up once by [`OwnedStdParams::fixup`].
struct OwnedStdParams {
    sps: StdVideoH264SequenceParameterSet,
    pps: vk::native::StdVideoH264PictureParameterSet,
    sps_lists: Option<StdVideoH264ScalingLists>,
    pps_lists: Option<StdVideoH264ScalingLists>,
    poc_offsets: Vec<i32>,
    vui: Option<StdVideoH264SequenceParameterSetVui>,
}

impl OwnedStdParams {
    /// Mirrors `params` (SPS/PPS) into the `Std*` structs. Scaling lists are handed over
    /// resolved (mask all-present) exactly when the bitstream carries them; otherwise both
    /// pointers stay null and the driver applies its defaults, which is what an SPS/PPS
    /// without scaling matrices means. VUI HRD data is not mirrored, so the HRD present
    /// flags stay clear (their values remain in `H264VuiParams` for a later phase).
    fn build(params: &CodecParams) -> Result<Box<Self>> {
        let h264 = params.h264.as_ref().ok_or(VkDecodeError::BadParams(
            "H.264 session parameters are missing",
        ))?;
        let level_idc = std_level_idc(params.level_idc).ok_or(VkDecodeError::BadParams(
            "SPS level_idc has no StdVideo equivalent",
        ))?;
        // The SPS std struct pairs `num_ref_frames_in_pic_order_cnt_cycle`
        // with `pOffsetForRefFrame`: a nonzero cycle with a short/null offset
        // array is invalid input, refused here instead of handing the driver
        // a null-from-empty pointer (which `fixup` would otherwise produce).
        if !poc_offsets_valid(
            u32::from(h264.num_ref_frames_in_pic_order_cnt_cycle),
            h264.offset_for_ref_frame.len(),
        ) {
            return Err(VkDecodeError::BadParams(
                "SPS POC cycle length has no matching offset_for_ref_frame entries",
            ));
        }
        let to_lists = |lists_4x4: &[[u8; 16]; 6], lists_8x8: &[[u8; 64]; 6]| {
            StdVideoH264ScalingLists {
                // Bits 0..6: the 4x4 lists, bits 6..12: the 8x8 lists (`std_video_h264.h`):
                // the parser already resolved defaults and fallback inference, so every
                // list is present and none defers to the driver's default matrix.
                scaling_list_present_mask: 0x0FFF,
                use_default_scaling_matrix_mask: 0,
                ScalingList4x4: *lists_4x4,
                ScalingList8x8: *lists_8x8,
            }
        };
        let sps_lists = h264
            .seq_scaling_matrix_present_flag
            .then(|| to_lists(&h264.scaling_lists_4x4, &h264.scaling_lists_8x8));
        // PPS-present flag only: with it clear the PPS `pScalingLists` pointer
        // stays null and the driver applies the SPS lists itself, instead of a
        // duplicate PPS copy handed over under a clear present flag.
        let pps_lists = h264
            .pic_scaling_matrix_present_flag
            .then(|| to_lists(&h264.pps_scaling_lists_4x4, &h264.pps_scaling_lists_8x8));
        let vui = h264.vui.as_ref().map(|vui| {
            let mut flags = unsafe { std::mem::zeroed::<StdVideoH264SpsVuiFlags>() };
            flags.set_aspect_ratio_info_present_flag(u32::from(vui.aspect_ratio_info_present_flag));
            flags.set_overscan_info_present_flag(u32::from(vui.overscan_info_present_flag));
            flags.set_overscan_appropriate_flag(u32::from(vui.overscan_appropriate_flag));
            flags.set_video_signal_type_present_flag(u32::from(vui.video_signal_type_present_flag));
            flags.set_video_full_range_flag(u32::from(vui.video_full_range_flag));
            flags
                .set_color_description_present_flag(u32::from(vui.colour_description_present_flag));
            flags.set_chroma_loc_info_present_flag(u32::from(vui.chroma_loc_info_present_flag));
            flags.set_timing_info_present_flag(u32::from(vui.timing_info_present_flag));
            flags.set_fixed_frame_rate_flag(u32::from(vui.fixed_frame_rate_flag));
            flags.set_bitstream_restriction_flag(u32::from(vui.bitstream_restriction_flag));
            // nal/vcl HRD present flags stay clear: the HRD parameter sets are not mirrored
            // (see H264VuiParams), and a set flag with a null pointer would be invalid.
            StdVideoH264SequenceParameterSetVui {
                flags,
                aspect_ratio_idc: u32::from(vui.aspect_ratio_idc),
                sar_width: vui.sar_width,
                sar_height: vui.sar_height,
                video_format: vui.video_format,
                colour_primaries: vui.colour_primaries,
                transfer_characteristics: vui.transfer_characteristics,
                matrix_coefficients: vui.matrix_coefficients,
                num_units_in_tick: vui.num_units_in_tick,
                time_scale: vui.time_scale,
                max_num_reorder_frames: u8::try_from(vui.max_num_reorder_frames).unwrap_or(u8::MAX),
                max_dec_frame_buffering: u8::try_from(vui.max_dec_frame_buffering)
                    .unwrap_or(u8::MAX),
                chroma_sample_loc_type_top_field: vui.chroma_sample_loc_type_top_field,
                chroma_sample_loc_type_bottom_field: vui.chroma_sample_loc_type_bottom_field,
                reserved1: 0,
                pHrdParameters: ptr::null(),
            }
        });
        let mut sps_flags = unsafe { std::mem::zeroed::<StdVideoH264SpsFlags>() };
        sps_flags.set_constraint_set0_flag(u32::from(h264.constraint_set0_flag));
        sps_flags.set_constraint_set1_flag(u32::from(h264.constraint_set1_flag));
        sps_flags.set_constraint_set2_flag(u32::from(h264.constraint_set2_flag));
        sps_flags.set_constraint_set3_flag(u32::from(h264.constraint_set3_flag));
        sps_flags.set_constraint_set4_flag(u32::from(h264.constraint_set4_flag));
        sps_flags.set_constraint_set5_flag(u32::from(h264.constraint_set5_flag));
        sps_flags.set_direct_8x8_inference_flag(u32::from(h264.direct_8x8_inference_flag));
        sps_flags.set_mb_adaptive_frame_field_flag(u32::from(h264.mb_adaptive_frame_field_flag));
        sps_flags.set_frame_mbs_only_flag(u32::from(h264.frame_mbs_only_flag));
        sps_flags
            .set_delta_pic_order_always_zero_flag(u32::from(h264.delta_pic_order_always_zero_flag));
        sps_flags.set_separate_colour_plane_flag(u32::from(h264.separate_colour_plane_flag));
        sps_flags.set_gaps_in_frame_num_value_allowed_flag(u32::from(
            h264.gaps_in_frame_num_value_allowed_flag,
        ));
        sps_flags.set_qpprime_y_zero_transform_bypass_flag(u32::from(
            h264.qpprime_y_zero_transform_bypass_flag,
        ));
        sps_flags.set_frame_cropping_flag(u32::from(h264.frame_cropping_flag));
        sps_flags
            .set_seq_scaling_matrix_present_flag(u32::from(h264.seq_scaling_matrix_present_flag));
        sps_flags.set_vui_parameters_present_flag(u32::from(h264.vui.is_some()));
        let mut pps_flags = unsafe { std::mem::zeroed::<StdVideoH264PpsFlags>() };
        pps_flags.set_transform_8x8_mode_flag(u32::from(h264.transform_8x8_mode_flag));
        pps_flags
            .set_redundant_pic_cnt_present_flag(u32::from(h264.redundant_pic_cnt_present_flag));
        pps_flags.set_constrained_intra_pred_flag(u32::from(h264.constrained_intra_pred_flag));
        pps_flags.set_deblocking_filter_control_present_flag(u32::from(
            h264.deblocking_filter_control_present_flag,
        ));
        pps_flags.set_weighted_pred_flag(u32::from(h264.weighted_pred_flag));
        pps_flags.set_bottom_field_pic_order_in_frame_present_flag(u32::from(
            h264.bottom_field_pic_order_in_frame_present_flag,
        ));
        pps_flags.set_entropy_coding_mode_flag(u32::from(h264.entropy_coding_mode_flag));
        pps_flags
            .set_pic_scaling_matrix_present_flag(u32::from(h264.pic_scaling_matrix_present_flag));
        let owned = Self {
            sps: StdVideoH264SequenceParameterSet {
                flags: sps_flags,
                profile_idc: params.profile_idc,
                level_idc,
                chroma_format_idc: u32::from(params.chroma_format_idc),
                seq_parameter_set_id: h264.sps_id,
                bit_depth_luma_minus8: params.bit_depth_luma - 8,
                bit_depth_chroma_minus8: params.bit_depth_chroma - 8,
                log2_max_frame_num_minus4: h264.log2_max_frame_num_minus4,
                pic_order_cnt_type: u32::from(h264.pic_order_cnt_type),
                offset_for_non_ref_pic: h264.offset_for_non_ref_pic,
                offset_for_top_to_bottom_field: h264.offset_for_top_to_bottom_field,
                log2_max_pic_order_cnt_lsb_minus4: h264.log2_max_pic_order_cnt_lsb_minus4,
                num_ref_frames_in_pic_order_cnt_cycle: h264.num_ref_frames_in_pic_order_cnt_cycle,
                max_num_ref_frames: u8::try_from(params.max_num_ref_frames).unwrap_or(u8::MAX),
                reserved1: 0,
                pic_width_in_mbs_minus1: h264.pic_width_in_mbs_minus1,
                pic_height_in_map_units_minus1: h264.pic_height_in_map_units_minus1,
                frame_crop_left_offset: h264.frame_crop_left_offset,
                frame_crop_right_offset: h264.frame_crop_right_offset,
                frame_crop_top_offset: h264.frame_crop_top_offset,
                frame_crop_bottom_offset: h264.frame_crop_bottom_offset,
                reserved2: 0,
                pOffsetForRefFrame: ptr::null(),
                pScalingLists: ptr::null(),
                pSequenceParameterSetVui: ptr::null(),
            },
            pps: vk::native::StdVideoH264PictureParameterSet {
                flags: pps_flags,
                seq_parameter_set_id: h264.sps_id,
                pic_parameter_set_id: h264.pps_id,
                num_ref_idx_l0_default_active_minus1: h264.num_ref_idx_l0_default_active_minus1,
                num_ref_idx_l1_default_active_minus1: h264.num_ref_idx_l1_default_active_minus1,
                weighted_bipred_idc: u32::from(h264.weighted_bipred_idc),
                pic_init_qp_minus26: h264.pic_init_qp_minus26,
                pic_init_qs_minus26: h264.pic_init_qs_minus26,
                chroma_qp_index_offset: h264.chroma_qp_index_offset,
                second_chroma_qp_index_offset: h264.second_chroma_qp_index_offset,
                pScalingLists: ptr::null(),
            },
            sps_lists,
            pps_lists,
            poc_offsets: h264.offset_for_ref_frame.clone(),
            vui,
        };
        // Box first, fix up second: the internal pointers must address the
        // boxed allocation, never the stack local they were built in.
        let mut boxed = Box::new(owned);
        boxed.fixup();
        Ok(boxed)
    }

    /// Points the SPS/PPS pointers at this struct's own fields. Call once the struct is
    /// behind its final `Box` (the box move is what stability rests on).
    fn fixup(&mut self) {
        self.sps.pScalingLists = self.sps_lists.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.sps.pSequenceParameterSetVui = self.vui.as_ref().map_or(ptr::null(), ptr::from_ref);
        self.sps.pOffsetForRefFrame = if self.poc_offsets.is_empty() {
            ptr::null()
        } else {
            self.poc_offsets.as_ptr()
        };
        self.pps.pScalingLists = self.pps_lists.as_ref().map_or(ptr::null(), ptr::from_ref);
    }
}

/// `level_idc` (SPS syntax value, e.g. 42) to `StdVideoH264LevelIdc` (e.g. 12).
fn std_level_idc(level_idc: u32) -> Option<u32> {
    Some(match level_idc {
        10 => 0,
        11 => 1,
        12 => 2,
        13 => 3,
        20 => 4,
        21 => 5,
        22 => 6,
        30 => 7,
        31 => 8,
        32 => 9,
        40 => 10,
        41 => 11,
        42 => 12,
        50 => 13,
        51 => 14,
        52 => 15,
        60 => 16,
        61 => 17,
        62 => 18,
        _ => return None,
    })
}

/// Destination sink for packed Vulkan Video bitstream bytes without an intermediate heap `Vec<u8>`.
pub(super) trait BitstreamSink {
    fn byte_len(&self) -> usize;
    fn append(&mut self, bytes: &[u8]) -> Option<()>;
}

impl BitstreamSink for Vec<u8> {
    fn byte_len(&self) -> usize {
        self.len()
    }

    fn append(&mut self, bytes: &[u8]) -> Option<()> {
        self.extend_from_slice(bytes);
        Some(())
    }
}

/// Host-visible mapped GPU staging buffer written once per decode submission.
pub(super) struct MappedSlice<'a> {
    ptr: *mut u8,
    capacity: usize,
    written: usize,
    _lifetime: std::marker::PhantomData<&'a mut [u8]>,
}

impl<'a> MappedSlice<'a> {
    /// Wrap a host-mapped staging buffer of `capacity` bytes.
    ///
    /// # Safety
    ///
    /// `ptr` must point to `capacity` host-visible writable bytes that remain valid and unaliased
    /// for `'a` while no GPU command reads from this ring slot.
    pub(super) unsafe fn new(ptr: *mut u8, capacity: usize) -> Self {
        Self {
            ptr,
            capacity,
            written: 0,
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Zero any alignment padding between `self.written` and `padded`.
    pub(super) fn zero_pad(self, padded: usize) {
        if padded > self.written && padded <= self.capacity {
            // SAFETY: constructor guarantees `capacity` writable, exclusively borrowed bytes at `ptr`.
            unsafe {
                ptr::write_bytes(self.ptr.add(self.written), 0, padded - self.written);
            }
        }
    }
}

impl BitstreamSink for MappedSlice<'_> {
    fn byte_len(&self) -> usize {
        self.written
    }

    fn append(&mut self, bytes: &[u8]) -> Option<()> {
        let end = self.written.checked_add(bytes.len())?;
        if end > self.capacity {
            return None;
        }
        if !bytes.is_empty() {
            // SAFETY: `end <= self.capacity` and `self` exclusively owns the mapped range.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(self.written), bytes.len());
            }
        }
        self.written = end;
        Some(())
    }
}

/// Total Annex-B packed length (`4 + slice.len()` per slice) while bounds-checking each range.
pub(super) fn annex_b_slices_len<'a>(
    au: &[u8],
    ranges: impl IntoIterator<Item = &'a std::ops::Range<usize>>,
) -> Option<usize> {
    let mut total = 0usize;
    for range in ranges {
        let slice = au.get(range.clone())?;
        total = total.checked_add(4)?.checked_add(slice.len())?;
    }
    Some(total)
}

/// Round `packed_len` up to `min_alignment`; returns `Some(Err(padded))` if over `capacity`.
pub(super) fn padded_bitstream_size(
    packed_len: usize,
    min_alignment: u64,
    capacity: usize,
) -> Option<std::result::Result<usize, usize>> {
    let alignment = usize::try_from(min_alignment).ok()?.max(1);
    let padded = packed_len.checked_next_multiple_of(alignment)?;
    if padded > capacity {
        Some(Err(padded))
    } else {
        Some(Ok(padded))
    }
}

/// Appends one access unit's slices to `out` as Annex-B NAL units (fresh start codes,
/// emulation-prevention bytes inside the copied ranges preserved) and returns each slice's
/// offset in `out`. This is the bitstream-buffer layout the H.264 decode info points at:
/// `pSliceOffsets` are exactly these offsets into the `VkBuffer` the bytes are copied to.
fn pack_slice_ranges(
    au: &[u8],
    info: &PictureInfo,
    out: &mut impl BitstreamSink,
) -> Result<Vec<u32>> {
    let mut offsets = Vec::with_capacity(info.slices.len());
    for slice in &info.slices {
        let start = u32::try_from(out.byte_len()).map_err(|_| VkDecodeError::Overflow)?;
        offsets.push(start);
        out.append(&[0, 0, 0, 1]).ok_or(VkDecodeError::Overflow)?;
        out.append(
            au.get(slice.nal_range.clone())
                .ok_or(VkDecodeError::Overflow)?,
        )
        .ok_or(VkDecodeError::Overflow)?;
    }
    Ok(offsets)
}

/// A live Vulkan Video H.264 decode session: the probe's chosen device/queue, the video
/// session + parameters, the DPB/output image pools, a ring of
/// command-buffer/fence/bitstream-buffer triples for fully-async submits, and one
/// timeline semaphore signalled per picture. Not thread-safe; one session per stream,
/// in-order submits (the verification readback drains the ring before copying).
pub struct Session {
    instance: ash::Instance,
    /// Last-owner device destructor (see [`DeviceGuard`]): for an owned session it holds
    /// the loader entry and instance and destroys device+instance when its last `Arc`
    /// drops (the session's own clone at teardown, or a surviving lease's later); for a
    /// shared session it destroys nothing — the lender owns the device.
    device_guard: Arc<DeviceGuard>,
    /// The shared device's queue lock (`*mut SDL_Mutex`), taken around every submit on a
    /// shared device; null for an owned session, whose queues nobody else submits on.
    queue_lock: *mut std::ffi::c_void,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    copy_queue: vk::Queue,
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
    /// the verification copy, the AV1 show-existing copy): its submits are
    /// fence-waited in place, unlike the async decode ring's. Decode submits
    /// never record here.
    commands: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_commands: vk::CommandBuffer,
    /// The auxiliary path's fence (see `commands`), plus whether a submit on it is in flight.
    fence: vk::Fence,
    fence_in_flight: AtomicBool,
    /// The fully-async decode ring (filled by `open_decode_ring` at open):
    /// one command buffer, fence and bitstream buffer per in-flight slot, so
    /// `decode_picture` acknowledges submits without a per-picture CPU wait.
    ring: Vec<DecodeRingSlot>,
    /// In-flight accounting for `ring` (see `RingTracker`).
    tracker: RingTracker,
    /// DPB pool images: one per slot in separate mode; exactly one layered
    /// image (`arrayLayers = layered_array_layers`, one 2D-array view) in
    /// layered mode, addressed per slot by `dpb_view_and_layer`.
    dpb_images: Vec<PictureSlot>,
    /// Layered-DPB mode (see `layered_dpb_required`): the single DPB image's
    /// `arrayLayers` is the caps' `maxDpbSlots`.
    layered_dpb: bool,
    layered_array_layers: u32,
    /// The probed `VkComponentMapping`s of the DPB/output formats, applied to
    /// every picture view of that format (never assumed identity).
    dpb_component_mapping: vk::ComponentMapping,
    output_component_mapping: vk::ComponentMapping,
    /// Free output slots (`Distinct` only): taken by `decode_picture`, returned by the
    /// picture lease's drop. Leased slots are absent from the pool, so session teardown
    /// (which clears the pool) cannot destroy a picture a presenter still holds.
    output_pool: Arc<SlotPool>,
    /// This session's generation stamp ([`next_session_generation`]).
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
    /// The `maxActiveReferencePictures` this session was created with: a picture
    /// naming more distinct active references is refused before submit.
    active_reference_pictures: u32,
    /// `delta_poc_bottom` recorded per DPB slot when its picture was applied, so
    /// active-reference `PicOrderCnt` stays consistent even after MMCO op 5 rebasing.
    slot_poc_delta: Vec<i32>,
    /// The full parameter set this session opened with: a picture whose
    /// parameters differ in any field (not just the SPS/PPS ids) is refused.
    opened_params: CodecParams,
    dpb: Dpb,
    /// Kept alive for the session: the SPS/PPS structs inside the video session point here.
    #[allow(dead_code)]
    std_params: Box<OwnedStdParams>,
    sps_id: u8,
    pps_id: u8,
    /// The open-time bitstream buffer, moved into ring slot 0 by
    /// `open_decode_ring` (null handles afterwards; `Drop` skips nulls, so a
    /// session whose ring never built still frees exactly this buffer once).
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
    bitstream_capacity: usize,
    min_bitstream_size_alignment: u64,
}

// SAFETY: a session is owned outright by one decoder at a time and moved only by ownership
// (never shared); its methods take `&mut self` for every submit, and the raw staging pointer
// is touched only by that owner. Moving it between threads therefore cannot race itself.
unsafe impl Send for Session {}

/// The probe's per-device decision record: everything the capability queries answered,
/// formatted verbatim for the log and the ignored test's output.
pub(super) struct Probe {
    pub(super) device_name: String,
    pub(super) queue_family: u32,
    /// `queueCount` of the chosen decode family (0 is refused at the probe):
    /// a family with no queues can never carry the decode submits.
    pub(super) queue_count: u32,
    pub(super) decode_flags: vk::VideoDecodeCapabilityFlagsKHR,
    /// `VkVideoCapabilitiesKHR::flags`: `SEPARATE_REFERENCE_IMAGES` decides
    /// the layered-vs-separate DPB pool shape (see `layered_dpb_required`).
    pub(super) capability_flags: vk::VideoCapabilityFlagsKHR,
    pub(super) max_dpb_slots: u32,
    pub(super) max_active_reference_pictures: u32,
    pub(super) min_coded: vk::Extent2D,
    pub(super) max_coded: vk::Extent2D,
    pub(super) granularity: vk::Extent2D,
    pub(super) min_bitstream_offset_alignment: u64,
    pub(super) min_bitstream_size_alignment: u64,
    pub(super) std_header_version: u32,
    pub(super) std_header_name: String,
    /// The driver's own `VkExtensionProperties` answer, passed verbatim as
    /// `VkVideoSessionCreateInfoKHR::pStdHeaderVersion`: the spec allows NULL (the
    /// driver then picks its highest), but passing the driver's answer is what
    /// working Vulkan decode stacks do and keeps every driver on its supported path.
    pub(super) std_header: vk::ExtensionProperties,
    /// The codec segment's max level idc as answered for the probed profile
    /// (H.264 or H.265, per [`probe_device_general`]'s operation).
    pub(super) codec_max_level_idc: u32,
    pub(super) field_offset_granularity: vk::Offset2D,
}

impl Probe {
    pub(super) fn describe(&self) -> String {
        format!(
            "device={:?} decode_family={} queue_count={} decode_flags=0x{:x} (DISTINCT={} COINCIDE={}) \
             capability_flags=0x{:x} (SEPARATE_REFERENCE_IMAGES={} layered_dpb={}) \
             max_dpb_slots={} max_active_reference_pictures={} coded_extent={}x{}..{}x{} \
             granularity={}x{} bitstream_align(offset={},size={}) std_header={} v{} \
             codec_max_level_idc={} field_offset_granularity=({},{})",
            self.device_name,
            self.queue_family,
            self.queue_count,
            self.decode_flags.as_raw(),
            self.decode_flags
                .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT),
            self.decode_flags
                .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE),
            self.capability_flags.as_raw(),
            self.capability_flags
                .contains(vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES),
            layered_dpb_required(self.capability_flags, self.decode_flags),
            self.max_dpb_slots,
            self.max_active_reference_pictures,
            self.min_coded.width,
            self.min_coded.height,
            self.max_coded.width,
            self.max_coded.height,
            self.granularity.width,
            self.granularity.height,
            self.min_bitstream_offset_alignment,
            self.min_bitstream_size_alignment,
            self.std_header_name,
            self.std_header_version,
            self.codec_max_level_idc,
            self.field_offset_granularity.x,
            self.field_offset_granularity.y,
        )
    }
}

/// Where an open gets its instance and logical device: made here, or lent by the caller.
/// Built once per open and moved once into `open_inner`, so the large shared
/// payload never reaches a hot path (boxing it would churn every sibling session).
#[allow(clippy::large_enum_variant)]
pub(super) enum OpenSource {
    /// [`Session::open`] creates the instance and device; the session destroys both.
    Owned,
    /// [`Session::open_on_device`] decodes on the caller's device and destroys neither.
    Shared(SharedDevice),
}

impl Session {
    /// Probes the loader's devices for H.264 Vulkan Video decode of `params`' profile and
    /// opens a session on the first device that offers it. The capability answers are logged
    /// (`eprintln!`) before any unsupported return, so a refusing driver still leaves its
    /// exact caps on record. `bitstream_capacity` bounds one access unit's packed slices.
    pub fn open(params: &CodecParams, bitstream_capacity: usize) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Owned)
    }

    /// Opens a session on the caller's shared device (`shared`): the probe, formats and
    /// capability checks run against that one physical device, the video session and
    /// picture pools are created on that logical device, and every submit takes
    /// `shared.queue_lock` when it has one — so a presenter on the same device can sample
    /// the leased output images in place. The session never destroys the shared instance
    /// or device ([`DeviceOwnership::Shared`]); the caller keeps them alive for the
    /// session's life. A device made without the video extensions or without a queue in
    /// its H.264 decode family is an [`VkDecodeError::Unsupported`] naming what is missing.
    pub fn open_on_device(
        params: &CodecParams,
        bitstream_capacity: usize,
        shared: SharedDevice,
    ) -> Result<Self> {
        Self::open_inner(params, bitstream_capacity, OpenSource::Shared(shared))
    }

    fn open_inner(
        params: &CodecParams,
        bitstream_capacity: usize,
        source: OpenSource,
    ) -> Result<Self> {
        let (sps_id, pps_id, coded, log2_max_frame_num_minus4) = open_params(params)?;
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
                        VkDecodeError::Unsupported(format!(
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
                    // Env-gated diagnostic (owned opens only): enable
                    // VK_EXT_debug_utils when requested and listed, then install
                    // the messenger below; the default path creates neither.
                    let validation_wanted = vk_validation_extension_listed(&entry);
                    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
                    let mut create_info = vk::InstanceCreateInfo::default().application_info(&app);
                    let validation_names = [ash::ext::debug_utils::NAME.as_ptr()];
                    if validation_wanted {
                        create_info = create_info.enabled_extension_names(&validation_names);
                    }
                    let instance = entry.create_instance(&create_info, None).map_err(|e| {
                        VkDecodeError::Unsupported(format!("cannot create a Vulkan instance ({e})"))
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
                            return Err(VkDecodeError::Vulkan(e));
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
            // The probe: extensions, then a decode queue family, then capability answers.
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
                let probed = match probe_device(&instance, &instance_fns, physical, params, &coded)
                {
                    Ok(Some(found)) => found,
                    Ok(None) => continue,
                    Err(e) => {
                        eprintln!("nightjar vk_decode probe: {e}");
                        if first_refusal.is_none() {
                            first_refusal = Some(e.to_string());
                        }
                        continue;
                    }
                };
                let (family, probe) = probed;
                eprintln!("nightjar vk_decode probe: {}", probe.describe());
                // Formats for the two modes; the probe's usage asks already include SAMPLED.
                let found = match probe_formats(
                    &instance,
                    &instance_fns,
                    physical,
                    params,
                    probe.decode_flags,
                ) {
                    Ok(Some(found)) => found,
                    Ok(None) => {
                        eprintln!(
                            "nightjar vk_decode probe: no picture format for {} on {:?}",
                            probe.describe(),
                            probe.device_name
                        );
                        continue;
                    }
                    Err(e) => {
                        eprintln!("nightjar vk_decode probe: format query failed: {e}");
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
                         VK_KHR_video_decode_h264 with an H.264 decode queue family \
                         (see the probe lines above for each device's caps)",
                    ),
                };
            };
            // A shared open that named a video queue family must agree with the probe:
            // decoding on a family the probe did not approve would submit blind.
            if let Some(wanted) = video_family_hint
                && wanted != queue_family
            {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(format!(
                    "the shared device's video queue family {wanted} does not decode H.264 \
                     (the probe found family {queue_family} on {:?})",
                    probe.device_name
                ));
            }
            // Leased output needs the presenter's picture to outlive its decode without
            // blocking the DPB: `Dpb::apply_picture` owns slot choice and cannot skip a
            // leased slot, so `Coincide` (output == DPB image) is refused here, visibly,
            // and only `Distinct` (separate output ring, sized slots + 2) opens.
            if mode == OutputMode::Coincide {
                eprintln!(
                    "nightjar vk_decode probe: {} offers only DPB-and-output coincide, \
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
            // Level vs caps: an SPS level above the probed codec maximum is
            // refused visibly at open (FFmpeg `libavcodec/vulkan_decode.c:1026-1028`).
            eprintln!(
                "nightjar vk_decode probe: {} level_idc={} (std {:?}) vs codec_max_level_idc={}",
                probe.device_name,
                params.level_idc,
                std_level_idc(params.level_idc),
                probe.codec_max_level_idc
            );
            if h264_level_exceeds_caps(params.level_idc, probe.codec_max_level_idc) {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(format!(
                    "SPS level_idc {} exceeds the device's codec_max_level_idc {}; caps were: {}",
                    params.level_idc,
                    probe.codec_max_level_idc,
                    probe.describe()
                ));
            }
            // Format features: the picked DPB/output formats must carry the
            // decode usages in their optimal-tiling features, not just in the
            // video-format properties; refuse visibly otherwise. STORAGE on
            // the output is added only when the features allow it (FFmpeg
            // sets it on its output usage, `libavcodec/vulkan_decode.c:1241-1243`).
            let dpb_features = format_optimal_features(&instance, physical, dpb_props.format);
            let output_features = format_optimal_features(&instance, physical, output_props.format);
            eprintln!(
                "nightjar vk_decode probe: {} dpb_format={} optimal_features=0x{:x} \
                 output_format={} optimal_features=0x{:x} dpb_mapping={} output_mapping={}",
                probe.device_name,
                dpb_props.format.as_raw(),
                dpb_features.as_raw(),
                output_props.format.as_raw(),
                output_features.as_raw(),
                describe_component_mapping(dpb_props.component_mapping),
                describe_component_mapping(output_props.component_mapping),
            );
            if !dpb_format_features_ok(dpb_features) || !output_format_features_ok(output_features)
            {
                if owned {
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
            // Round the coded extent up to this device's picture-access
            // granularity (verified within its coded-extent range): every
            // picture image and every picture resource use the rounded extent
            // from here on (`Session::coded`), while the session itself is
            // created at the caps maxima below; the display crop is unchanged.
            let coded = match align_coded_extent(
                &coded,
                &probe.granularity,
                &probe.min_coded,
                &probe.max_coded,
            ) {
                Ok(aligned) => aligned,
                Err(e) => {
                    if owned {
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return Err(e);
                }
            };
            // Refuse visibly when the device cannot hold what the SPS needs,
            // instead of silently clamping slots/active below `max_num_ref_frames`:
            // the effective slot cap (driver maximum, floored at 1, capped at
            // MAX_DPB_SLOTS) must cover max_num_ref_frames + 2 slots, and the
            // driver's active-reference maximum must cover max_num_ref_frames.
            let needed_slots = params.max_num_ref_frames.saturating_add(2);
            if dpb_slot_cap(probe.max_dpb_slots) < needed_slots
                || probe.max_active_reference_pictures < params.max_num_ref_frames
            {
                if owned {
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return unsupported(format!(
                    "the device offers max_dpb_slots={} (effective cap {}) and \
                     max_active_reference_pictures={}, below the SPS needs \
                     ({} slots, {} active references); caps were: {}",
                    probe.max_dpb_slots,
                    dpb_slot_cap(probe.max_dpb_slots),
                    probe.max_active_reference_pictures,
                    needed_slots,
                    params.max_num_ref_frames,
                    probe.describe()
                ));
            }
            let copy_family = copy_family_hint
                .unwrap_or_else(|| copy_queue_family(&instance, physical, queue_family));
            // The logical device: created here on the decode family (and the copy family
            // when it differs) for an owned session, or the caller's shared device, whose
            // queues already exist (the renderer's device made its decode queues beside
            // its own). Either way the DeviceFn tables load from this instance's
            // get_device_proc_addr, and the queues come from the decode/copy families.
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
                    EXTENSIONS.iter().map(|name| name.as_ptr()).collect();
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
                // A loader answering null for an entry point means the shared device was
                // not created with the video decode extensions: refuse here, visibly,
                // never call through null into the driver.
                // Every video entry point this session (and its teardown) will
                // call through must be present: begin/end/control coding, the
                // decode itself, session memory query/bind, and the destroys
                // the open guards and `Drop` run. A null here is a device made
                // without the video extensions — refuse, never call through.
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
                        "vkCmdBeginVideoCodingKHR",
                        (video_queue.cmd_begin_video_coding_khr as usize),
                    ),
                    (
                        "vkCmdEndVideoCodingKHR",
                        (video_queue.cmd_end_video_coding_khr as usize),
                    ),
                    (
                        "vkCmdControlVideoCodingKHR",
                        (video_queue.cmd_control_video_coding_khr as usize),
                    ),
                    (
                        "vkCmdDecodeVideoKHR",
                        (decode_queue.cmd_decode_video_khr as usize),
                    ),
                    (
                        "vkGetVideoSessionMemoryRequirementsKHR",
                        (video_queue.get_video_session_memory_requirements_khr as usize),
                    ),
                    (
                        "vkBindVideoSessionMemoryKHR",
                        (video_queue.bind_video_session_memory_khr as usize),
                    ),
                    (
                        "vkDestroyVideoSessionKHR",
                        (video_queue.destroy_video_session_khr as usize),
                    ),
                    (
                        "vkDestroyVideoSessionParametersKHR",
                        (video_queue.destroy_video_session_parameters_khr as usize),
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
            // Session parameters first: the memory requirements below are queried against
            // the session that carries them.
            let std_params = match OwnedStdParams::build(params) {
                Ok(std_params) => std_params,
                Err(e) => {
                    if owned {
                        device.destroy_device(None);
                        destroy_instance_with_validation(&instance, &mut validation);
                    }
                    return Err(e);
                }
            };
            // Cap at MAX_DPB_SLOTS (60, see its doc): distinct outputs are
            // slots + 2 = 62 at most, strictly below the presenter's 64-image
            // wrap cache, so a huge driver-advertised DPB cannot outgrow it.
            let slots = (params.max_num_ref_frames + 2).clamp(1, dpb_slot_cap(probe.max_dpb_slots));
            // The session is created at the caps maxima (FFmpeg
            // `libavcodec/vulkan_decode.c:1359-1361` in master:
            // `maxCodedExtent`/`maxDpbSlots`/`maxActiveReferencePictures`
            // straight from `VkVideoCapabilitiesKHR`), while the picture
            // pools below stay sized to the stream (`slots`, stream coded
            // extent) — a session created at stream size is exactly the
            // shape some drivers fault on at the first decode.
            let active = probe.max_active_reference_pictures;
            // The profile chain also goes into every picture image's
            // `VkVideoProfileListInfoKHR` (VUID-VkImageCreateInfo-usage-04815), so it
            // lives past the session creation below.
            let (profile, mut usage_info, mut h264_profile) = video_profile(params);
            let profile = profile
                .push_next(&mut usage_info)
                .push_next(&mut h264_profile);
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
                let add_info = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
                    .std_sp_ss(std::slice::from_ref(&std_params.sps))
                    .std_pp_ss(std::slice::from_ref(&std_params.pps));
                let mut h264_params = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
                    .max_std_sps_count(1)
                    .max_std_pps_count(1)
                    .parameters_add_info(&add_info);
                let create = vk::VideoSessionParametersCreateInfoKHR::default()
                    .video_session(video_session)
                    .push_next(&mut h264_params);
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
                    return Err(VkDecodeError::Vulkan(result));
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
                if owned {
                    device.destroy_device(None);
                    destroy_instance_with_validation(&instance, &mut validation);
                }
                return Err(VkDecodeError::Vulkan(result));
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
                return Err(VkDecodeError::Vulkan(result));
            }
            requirements.truncate(memory_count as usize);
            eprintln!(
                "nightjar vk_decode: {} video-session memory requirements (bind indices {:?}, sizes {:?})",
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
                return Err(VkDecodeError::Vulkan(result));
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
                Err(e) => return Err(VkDecodeError::Vulkan(e)),
            };
            open_guard.record_semaphore(semaphore);
            let pool = match device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            ) {
                Ok(pool) => pool,
                Err(e) => return Err(VkDecodeError::Vulkan(e)),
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
                Err(e) => return Err(VkDecodeError::Vulkan(e)),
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
                    Err(e) => return Err(VkDecodeError::Vulkan(e)),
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
                Err(e) => return Err(VkDecodeError::Vulkan(e)),
            };
            open_guard.record_copy_commands(copy_commands);
            let fence = match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(fence) => fence,
                Err(e) => return Err(VkDecodeError::Vulkan(e)),
            };
            open_guard.record_fence(fence);
            // Bitstream staging buffer (host-visible; packed AU slices land here),
            // sized up to the driver's size alignment so the padded
            // `srcBufferRange` always fits the allocation (FFmpeg aligns the
            // range the same way, `libavcodec/vulkan_decode.c:461-462,500-502`).
            // `make_bitstream_buffer` cleans up its own partial failure.
            let bitstream_capacity = align_up_usize(
                bitstream_capacity,
                probe.min_bitstream_size_alignment as usize,
            )
            .ok_or(VkDecodeError::Overflow)?;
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
            // Ownership transfer: the loader entry (owned opens only) moves into the
            // device guard, which destroys device+instance when its last `Arc` drops —
            // after every leased slot that still needs the device. A shared open's guard
            // destroys nothing. The semaphore guard likewise outlives the session in
            // every output slot.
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
                // reconstruction target, so they carry DPB|DST (both verified
                // in the format's optimal-tiling features above; the format
                // itself was probed with the DPB usage alone, because a
                // combined DPB|DST usage query is refused by some drivers —
                // see `probe_formats_for_profile`).
                dpb_usage_flags: match mode {
                    OutputMode::Distinct => {
                        vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                            | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                    }
                    // Coincide images are also the output and presented picture
                    // (FFmpeg `libavcodec/vulkan_decode.c:1053-1056`).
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
                coded,
                display: (params.display_width, params.display_height),
                active_reference_pictures: active,
                slot_poc_delta: vec![0; slots as usize],
                opened_params: params.clone(),
                // Use the SPS `max_num_ref_frames` + 1 decode slot (capacity <= slots,
                // verified at open above) rather than inflating the SPS reference budget.
                dpb: Dpb::with_decode_slot(
                    params.max_num_ref_frames,
                    1u32 << (log2_max_frame_num_minus4 + 4),
                ),
                std_params,
                sps_id,
                pps_id,
                bitstream_buffer,
                bitstream_memory,
                bitstream_mapped,
                bitstream_capacity,
                min_bitstream_size_alignment: probe.min_bitstream_size_alignment.max(1),
            };
            // The async decode ring (command buffers, fences, per-slot
            // bitstream buffers) before the first-use reset: its slot 0 takes
            // the open-time bitstream buffer above.
            session.open_decode_ring(&mem_props)?;
            // First-use reset on the decode queue before any decode (FFmpeg
            // `decode_reset`, `libavcodec/vulkan_decode.c:1468-1472` calls it
            // at session init): begin/control(RESET)/end, submitted and waited.
            session.reset_video_session()?;
            session.make_picture_pools(slots, &mem_props, &probe, &profile)?;
            Ok(session)
        }
    }

    /// Allocates the DPB image pool (and the distinct output pool in `Distinct` mode),
    /// transitions DPB images to `VIDEO_DECODE_DPB_KHR` and distinct output images to
    /// `VIDEO_DECODE_DST_KHR`, and logs the mode taken.
    fn make_picture_pools(
        &mut self,
        slots: u32,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        probe: &Probe,
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<()> {
        // A DPB image without the DPB usage would violate
        // VUID-VkVideoBeginCodingInfoKHR-slotIndex-07245 at the first reference bind;
        // the probe now guarantees the bit, and this refuses visibly if it ever stops.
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
        // setup slot is the reconstruction target — matching the DPB image
        // usage exactly.
        let dpb_view_usage =
            vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
        // SAFETY: handles made by this session; the transition is fenced and waited here.
        unsafe {
            let empty_families: Arc<[u32]> = Arc::from([]);
            let mut dpb_images = Vec::new();
            if self.layered_dpb && self.mode == OutputMode::Distinct {
                // Layered DPB (FFmpeg `libavcodec/vulkan_decode.c:1410-1411,1415-1464`
                // in master): ONE image with `arrayLayers = maxDpbSlots` from
                // caps and a single 2D-array view; each slot's picture resource
                // selects its layer via `baseArrayLayer = slot`
                // (`libavcodec/vulkan_h264.c:146` in master).
                dpb_images.push(self.make_picture_image(
                    self.format,
                    self.dpb_create_flags,
                    self.dpb_usage_flags,
                    dpb_view_usage,
                    self.dpb_component_mapping,
                    self.layered_array_layers,
                    vk::SharingMode::EXCLUSIVE,
                    &empty_families,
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
                        vk::SharingMode::EXCLUSIVE,
                        &empty_families,
                        mem_props,
                        profile,
                        None,
                    )?);
                }
            }
            self.dpb_images = dpb_images;
            let mut output_handles: Vec<vk::Image> = Vec::new();
            if self.mode == OutputMode::Distinct {
                // Distinct output images are consumed on the presenter/copy queue
                // family (which typically differs from the dedicated decode family
                // on RADV, ANV and NVIDIA). Create them CONCURRENT over the unique
                // decode + copy + graphics families when > 1 family exists (as
                // FFmpeg's `hwcontext_vulkan.c` does), avoiding invalid one-sided
                // QFOT barriers and keeping AV1 `show_existing_frame` and dropped
                // frames spec-valid.
                let (output_sharing_mode, output_families_vec) = query_output_sharing_families(
                    &self.instance,
                    self.physical_device,
                    self.queue_family,
                    self.copy_family,
                );
                let output_families: Arc<[u32]> = Arc::from(output_families_vec);
                // Slots + 2: the presenter holds the shown frame while the next decodes, so
                // the output ring must outnumber the DPB (which stays session-owned).
                // Output slots enter the shared pool owning their image and the session
                // semaphore guard; a slot leaves the pool only by being leased.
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
                        output_sharing_mode,
                        &output_families,
                        mem_props,
                        profile,
                        Some(Arc::clone(&self.semaphore_guard)),
                    )?));
                }
                output_handles = output_slots.iter().map(|slot| slot.image).collect();
                self.output_pool = Arc::new(FreeList::new(output_slots));
            }
            eprintln!(
                "nightjar vk_decode: session open on {:?}: mode={} dpb_format={} \
                 output_format={} slots={} layered_dpb={} (array_layers={}) coded={}x{} \
                 dpb_mapping={} output_mapping={} caps: {}",
                probe.device_name,
                self.mode,
                self.format.as_raw(),
                self.output_format.as_raw(),
                slots,
                self.layered_dpb && self.mode == OutputMode::Distinct,
                if self.layered_dpb && self.mode == OutputMode::Distinct {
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
            // layered transition, `libavcodec/vulkan_decode.c:1441-1442` in
            // master; separate DPB images transition the same way on first
            // use, `:563-564`) — never WRITE-only.
            let layered = self.layered_dpb && self.mode == OutputMode::Distinct;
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
    /// session-owned DPB slots; either way the slot owns a [`DeviceGuard`] clone so its
    /// handles are destroyed on a live device whenever the slot finally drops.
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
        sharing_mode: vk::SharingMode,
        shared_families: &Arc<[u32]>,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        profile: &vk::VideoProfileInfoKHR<'_>,
        semaphore_guard: Option<Arc<SemaphoreGuard>>,
    ) -> Result<PictureSlot> {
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
            // Every image used as a video picture must carry the profile it belongs
            // to (VUID-VkImageCreateInfo-usage-04815); drivers look the profile up to
            // pick their decode paths, and an unprofiled image is undefined there.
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
                info = info.queue_family_indices(shared_families);
            }
            let image = self.device.create_image(&info, None)?;
            // Requirements recomputed from the image actually created (a
            // layered image's size is whatever the driver returns for its
            // `arrayLayers`, never slots × an assumed per-slot size).
            let mut requirements2 = vk::MemoryRequirements2::default();
            self.device.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2::default().image(image),
                &mut requirements2,
            );
            let requirements = requirements2.memory_requirements;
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
                    return Err(VkDecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self
                .device
                .bind_image_memory2(&[vk::BindImageMemoryInfo::default()
                    .image(image)
                    .memory(memory)
                    .memory_offset(0)])
            {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
                return Err(VkDecodeError::Vulkan(e));
            }
            // The view states the usage it is bound for: a reference slot's view must
            // carry VIDEO_DECODE_DPB (VUID-VkVideoBeginCodingInfoKHR-slotIndex-07245)
            // and a decode destination's VIDEO_DECODE_DST, independent of how a driver
            // inherits usage from a mutable/extended-usage image.
            let mut view_usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
            // Layered images get ONE 2D-array view over all layers (FFmpeg
            // `libavcodec/vulkan_video.c:309-324` in master); slots select
            // their layer via the picture resource's `baseArrayLayer`.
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
                    return Err(VkDecodeError::Vulkan(e));
                }
            };
            Ok(PictureSlot {
                image,
                memory,
                view,
                semaphore_guard,
                device_guard: Arc::clone(&self.device_guard),
                sharing_mode,
                shared_families: Arc::clone(shared_families),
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
    /// in separate mode (FFmpeg `libavcodec/vulkan_h264.c:146` in master:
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

    /// Decodes one access unit (`au` + its Phase-1 `info`) and acknowledges its
    /// submit without waiting for the GPU: the submit rides the async decode
    /// ring and its lease carries the timeline value the presenter waits on
    /// (see `begin_decode_submit` for the one bounded wait left, at ring wrap).
    /// Reference lists are Phase 1's DPB defaults for this picture; the picture is
    /// placed in the DPB after its lists are taken, matching the stateless contract.
    pub fn decode_picture(&mut self, au: &[u8], info: &PictureInfo) -> Result<DecodedPicture> {
        let h264 = info.params.h264.as_ref().ok_or(VkDecodeError::BadParams(
            "picture carries no H.264 session parameters",
        ))?;
        if h264.sps_id != self.sps_id || h264.pps_id != self.pps_id {
            return Err(VkDecodeError::ParameterChange(
                "parameter-set change needs a new video session (Phase 2 opens one per SPS/PPS)",
            ));
        }
        if !same_opened_params(&self.opened_params, &info.params) {
            return Err(VkDecodeError::ParameterChange(
                "parameter-set content changed under the same SPS/PPS ids (dimensions, \
                 cropping, depths, scaling lists or VUI differ from the opened set); \
                 a new video session is needed",
            ));
        }
        // Validate packed + aligned bitstream size before claiming a ring slot, then pack
        // directly into the host-visible staging buffer with no intermediate heap allocation.
        let packed_len = annex_b_slices_len(au, info.slices.iter().map(|s| &s.nal_range))
            .ok_or(VkDecodeError::Overflow)?;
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
            None => return Err(VkDecodeError::Overflow),
        };
        // Claim the next ring slot before touching its bitstream buffer: the
        // health poll (and, at ring wrap, the one bounded fence wait) proves
        // the GPU is done reading that slot's previous access unit.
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
            let offsets = pack_slice_ranges(au, info, &mut mapped)?;
            mapped.zero_pad(padded);
            offsets
        };
        // Reserve a free output slot before the DPB mutates: a [`VkDecodeError::PipelineFull`]
        // return must leave no trace (the next access unit still finds its references), and
        // a leased image is never a decode target. The lease owns the taken slot from here;
        // any error return below drops it, which returns the slot to the pool.
        if self.mode != OutputMode::Distinct {
            return unsupported(
                "coincident DPB output cannot be leased; distinct output images are required",
            );
        }
        let Some(output_slot) = self.output_pool.take() else {
            return Err(VkDecodeError::PipelineFull);
        };
        let lease = Arc::new(OutputLease::new(
            Arc::clone(&output_slot),
            self.signalled + 1,
            self.queue_family,
            self.output_format,
            self.generation,
            Arc::clone(&self.output_pool),
        ));
        // IDR pictures decode against the cleared DPB: empty set, never stale
        // pre-clear references. Non-IDR pictures submit every live DPB reference
        // slot so `ref_pic_list_modification` (RFI/LTR) can select any retained slot.
        let references = active_h264_references(&self.dpb, info);
        if references.len() > self.active_reference_pictures as usize {
            return unsupported(format!(
                "picture names {} active references, over this \
                 session's {} maxActiveReferencePictures",
                references.len(),
                self.active_reference_pictures
            ));
        }
        if references.len() >= self.dpb.capacity() {
            return Err(VkDecodeError::ReferenceEvicted);
        }
        // Insert through the DPB's protected allocation (see
        // `apply_picture_guarded`): listed, long-term and MMCO-named slots are
        // protected inside the DPB, eviction is transient-first, and an
        // `Exhausted` refusal propagates fatally before any mutation or
        // submission. An IDR clears the DPB in `apply_picture` regardless.
        let slot_index = apply_picture_guarded(&mut self.dpb, info)?;
        // Record this picture's bottom-field delta for later reference infos naming
        // this slot (see `build_h264_reference_info`).
        self.slot_poc_delta[slot_index] = info.delta_poc_bottom;
        let mut std_references: Vec<StdVideoDecodeH264ReferenceInfo> = Vec::new();
        let mut dpb_slot_infos: Vec<vk::VideoDecodeH264DpbSlotInfoKHR> = Vec::new();
        let mut resources = Vec::new();
        let mut slots = Vec::new();
        for reference in &references {
            resources.push(self.dpb_picture_resource(reference.slot));
        }
        for (index, reference) in references.iter().enumerate() {
            std_references.push(build_h264_reference_info(
                reference,
                self.slot_poc_delta[reference.slot],
            ));
            dpb_slot_infos.push(vk::VideoDecodeH264DpbSlotInfoKHR::default());
            slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(reference.slot as i32)
                    .picture_resource(&resources[index]),
            );
        }
        for (index, std_reference) in std_references.iter().enumerate() {
            dpb_slot_infos[index] =
                vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(std_reference);
        }
        let mut reference_slots = Vec::new();
        for (index, slot) in slots.iter().enumerate() {
            let mut chained = *slot;
            chained.p_next = ptr::from_ref(&dpb_slot_infos[index]).cast_mut().cast();
            reference_slots.push(chained);
        }
        // The current picture: DPB slot for references, the reserved leased output image
        // for display (Distinct only; open refuses Coincide above).
        let dpb_resource = self.dpb_picture_resource(slot_index);
        let output_resource = self.picture_resource(&output_slot);
        // `vkCmdDecodeVideoKHR` requires pSetupReferenceSlot whenever `maxDpbSlots > 0`,
        // even for a picture the bitstream does not mark as a reference (the slot then
        // serves only reconstruction), and always wants the reconstructed picture's
        // reference info chained. The slot is activated only when the codec semantics
        // request reference picture setup (is_reference, from nal_ref_idc).
        let setup_reference = build_h264_setup_reference_info(&self.dpb, slot_index, info);
        let setup_dpb_slot_info =
            vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&setup_reference);
        let mut setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(slot_index as i32)
            .picture_resource(&dpb_resource);
        setup_slot.p_next = ptr::from_ref(&setup_dpb_slot_info).cast_mut().cast();
        // The reconstructed picture's resource must be bound in the coding scope before
        // the decode activates its DPB slot: add it as an inactive reference
        // (slotIndex -1) unless that slot is already bound active, exactly as working
        // Vulkan decode stacks do. The decode's own active list stays `reference_slots`.
        let begin_reference_slots = begin_reference_slots(&reference_slots, setup_slot);
        let output_image = lease.image();
        let mut pic_flags = unsafe { std::mem::zeroed::<StdVideoDecodeH264PictureInfoFlags>() };
        pic_flags.set_is_intra(u32::from(matches!(
            info.slice_type,
            SliceKind::I | SliceKind::Si
        )));
        pic_flags.set_IdrPicFlag(u32::from(info.is_idr));
        pic_flags.set_is_reference(u32::from(info.is_reference));
        // Frame pictures only in this phase: PictureInfo carries no field flags yet.
        let std_picture = StdVideoDecodeH264PictureInfo {
            flags: pic_flags,
            seq_parameter_set_id: h264.sps_id,
            pic_parameter_set_id: h264.pps_id,
            reserved1: 0,
            reserved2: 0,
            frame_num: info.frame_num as u16,
            idr_pic_id: info.idr_pic_id,
            PicOrderCnt: [info.poc, info.poc + info.delta_poc_bottom],
        };
        let mut h264_picture = vk::VideoDecodeH264PictureInfoKHR::default()
            .std_picture_info(&std_picture)
            .slice_offsets(&slice_offsets);
        // Direct field sets for the fields ash generates no builder for.
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.ring[ring_slot].bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(padded as u64)
            .reference_slots(&reference_slots)
            .push_next(&mut h264_picture);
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
        // Acknowledged, not completed: the ring fence confirms this submit at
        // a later submit entry (or a drain). The lease's timeline value is
        // what the presenter waits on before sampling the output image.
        self.tracker.record_submit(value, ring_slot);
        Ok(DecodedPicture {
            slot: slot_index,
            output_image,
            semaphore_value: value,
            lease,
        })
    }

    /// Builds the async decode ring at open (see [`make_decode_ring`]): the
    /// open-time bitstream buffer moves into slot 0, the other slots allocate
    /// their own. On failure the session's `Drop` frees whatever exists (the
    /// ring allocation destroys its own partial work, legacy handles nulled).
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
            )?
        };
        Ok(())
    }

    /// Non-blocking health poll (submit entry): probes every outstanding ring
    /// fence and advances the confirmed count over the signalled prefix. A
    /// fence-status error (device loss included) is fatal here, at most one
    /// ring-depth of frames after it happened. Returns the confirmed count.
    fn poll_ring(&mut self) -> Result<u64> {
        let slots = self.tracker.outstanding_slots();
        if slots.is_empty() {
            return Ok(self.tracker.confirmed());
        }
        let mut statuses = Vec::with_capacity(slots.len());
        for slot in slots {
            // SAFETY: plain Vulkan call on this session's ring fence.
            statuses.push(unsafe { self.device.get_fence_status(self.ring[slot].fence) }?);
        }
        Ok(self.tracker.advance(&statuses))
    }

    /// How many decodes the GPU has confirmed complete (their ring fences
    /// signalled), after a non-blocking poll. This — not submit returns — is
    /// the count pipeline stall accounting keys off under async submission.
    pub fn confirmed_decoded(&mut self) -> Result<u64> {
        self.poll_ring()
    }

    /// Bounded wait for one ring slot's fence (ring wrap / drain only). Never
    /// called under `queue_lock` (submits take it only around `queue_submit2`).
    fn wait_ring_fence(&self, slot: usize) -> Result<()> {
        // SAFETY: plain Vulkan call on this session's ring fence.
        unsafe {
            match self.device.wait_for_fences(
                &[self.ring[slot].fence],
                true,
                WAIT.as_nanos() as u64,
            ) {
                Ok(()) => Ok(()),
                Err(vk::Result::TIMEOUT) => Err(VkDecodeError::FenceTimeout),
                Err(e) => Err(VkDecodeError::Vulkan(e)),
            }
        }
    }

    /// Submit-entry gate for one decode: health-poll outstanding fences, then
    /// — only when the ring is full — bounded-wait the oldest fence so its
    /// slot (command buffer + bitstream buffer) may be reused. Returns the
    /// ring slot this submit records into.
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
    /// each as it signals. The verification readback (and AV1's show-existing
    /// copy) run synchronously: they drain first so their auxiliary submits
    /// observe completed decode work exactly as the synchronous session did,
    /// and so no auxiliary submit re-records a command buffer still in flight
    /// on another queue. Not a submit-path wait.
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
            self.submit_sync_fence(self.queue, submit)?;
            Ok(())
        }
    }

    /// Records barriers + begin/decode/end on ring `slot`'s command buffer
    /// and submits it, signalling the timeline semaphore one past
    /// [`Session::signalled`], without waiting for the fence: the caller
    /// records the submit in the ring tracker, and the slot is re-recorded
    /// only after its fence is waited at ring wrap (`begin_decode_submit`).
    /// `barrier_images` are `(image, is_dpb, layer_count)` triples (`true` =
    /// DPB-role image); duplicates by image handle are dropped here.
    fn submit_decode(
        &mut self,
        slot: usize,
        decode_info: &vk::VideoDecodeInfoKHR<'_>,
        reference_slots: &[vk::VideoReferenceSlotInfoKHR<'_>],
        barrier_images: &[(vk::Image, bool, u32)],
    ) -> Result<()> {
        // SAFETY: plain Vulkan calls on this session's handles; the ring
        // slot's command buffer and fence were proven free (and its fence
        // resettable) by `begin_decode_submit` before staging.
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
            // plus per-image barriers — DPB images enter with READ|WRITE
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
            // `queue_lock` is taken only around this call (`submit2`), never
            // across a wait — there is no wait here any more.
            self.submit2(self.queue, &[submit], fence)?;
            Ok(())
        }
    }

    /// Submits on `queue` of this session's device, taking the shared device's queue lock
    /// around the submit when there is one: on a shared (the renderer's) device every
    /// submitter holds that mutex, because the renderer waits for the whole device under
    /// it and wants every queue left alone for that wait. An owned session's queues are
    /// submitted on by this session alone, so its lock is null and nothing is taken.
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

    /// Waits for the submission fence (per-submit completion, distinct from the timeline
    /// semaphore the caller also waits on to prove the signalled value arrived).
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
                Err(vk::Result::TIMEOUT) => Err(VkDecodeError::FenceTimeout),
                Err(e) => Err(VkDecodeError::Vulkan(e)),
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
                Err(vk::Result::TIMEOUT) => Err(VkDecodeError::Timeout),
                Err(e) => Err(VkDecodeError::Vulkan(e)),
            }
        }
    }

    /// Verification-only readback: copies plane 0 of `image` (a just-decoded output) into a
    /// host-visible linear image and returns its display rows tightly packed. The image is
    /// returned to the decode-destination layout before returning. When the copy queue is a
    /// different family than the decode queue, the release/acquire barrier pair runs around
    /// the copy (each half on its own queue, fenced in between). Rows are
    /// `display_width * plane0_bytes_per_sample(output_format)` bytes: 1-byte samples for
    /// 8-bit, 2-byte (16-bit, samples in the high bits) for 10-bit — the layout an FFmpeg
    /// P010 software plane 0 has in memory, rows tight here, linesize-padded there.
    pub fn copy_plane0_to_host(&mut self, image: vk::Image) -> Result<Vec<u8>> {
        // Readback is synchronous by contract (the gate reads pixels the
        // moment this returns): drain every outstanding decode first — under
        // async submission the copy below would otherwise race the decode
        // still writing `image`, and its auxiliary submits share the session
        // command buffer/fence the ring's submits must not overlap.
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
                    return Err(VkDecodeError::Vulkan(e));
                }
            };
            if let Err(e) = self.device.bind_image_memory(staging, memory, 0) {
                cleanup(&self.device, staging, Some(memory));
                return Err(VkDecodeError::Vulkan(e));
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

pub(super) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Computes the Vulkan sharing mode and unique queue-family index list for a distinct
/// Vulkan Video output image shared between `decode_family` and consumer queue families
/// (`copy_family` and every physical-device `GRAPHICS` family).
///
/// Returns `(SharingMode::CONCURRENT, families)` whenever at least two unique queue
/// families are present (`VUID-VkImageCreateInfo-sharingMode-00942` / `01420`), or
/// `(SharingMode::EXCLUSIVE, Vec::new())` when every consumer shares `decode_family`.
pub(super) fn output_sharing_families(
    decode_family: u32,
    copy_family: u32,
    graphics_families: impl IntoIterator<Item = u32>,
) -> (vk::SharingMode, Vec<u32>) {
    let mut families = vec![decode_family];
    if !families.contains(&copy_family) {
        families.push(copy_family);
    }
    for family in graphics_families {
        if !families.contains(&family) {
            families.push(family);
        }
    }
    if families.len() > 1 {
        (vk::SharingMode::CONCURRENT, families)
    } else {
        (vk::SharingMode::EXCLUSIVE, Vec::new())
    }
}

/// Queries the physical device's `GRAPHICS` queue families and returns
/// [`output_sharing_families`] for distinct output images of a session decoding on
/// `decode_family` with readback/copy family `copy_family`.
///
/// # Safety
/// `physical` must belong to `instance`.
pub(super) unsafe fn query_output_sharing_families(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    decode_family: u32,
    copy_family: u32,
) -> (vk::SharingMode, Vec<u32>) {
    // SAFETY: Caller guarantees `physical` belongs to `instance`.
    let qfs = unsafe { queue_families(instance, physical) };
    let graphics = qfs
        .iter()
        .enumerate()
        .filter_map(|(index, &(flags, _, count))| {
            (count > 0 && flags.contains(vk::QueueFlags::GRAPHICS)).then_some(index as u32)
        });
    output_sharing_families(decode_family, copy_family, graphics)
}

/// Pre-copy barrier recorded on `copy_queue` in `copy_plane0_to_host` (after `drain_ring`
/// has fence-waited every decode submit on the host). Uses `VK_QUEUE_FAMILY_IGNORED` for
/// both same-family (`EXCLUSIVE`) and cross-family (`CONCURRENT`) output images, and never
/// puts `VIDEO_DECODE_KHR` stage/access masks on a non-decode copy queue
/// (`VUID-vkCmdPipelineBarrier2-srcStageMask-03849` / `03851`).
pub(super) fn readback_pre_copy_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    same_family: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let (src_stage, src_access) = if same_family {
        (
            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
        )
    } else {
        (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::NONE,
        )
    };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .old_layout(vk::ImageLayout::VIDEO_DECODE_DST_KHR)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
}

/// Post-copy restore barrier recorded on `copy_queue` (and fence-waited before returning)
/// in `copy_plane0_to_host`. Restores `TRANSFER_SRC_OPTIMAL` -> `VIDEO_DECODE_DST_KHR`
/// with `VK_QUEUE_FAMILY_IGNORED` and never puts `VIDEO_DECODE_KHR` stage/access masks on
/// a non-decode copy queue (`VUID-vkCmdPipelineBarrier2-dstStageMask-03850`).
pub(super) fn readback_post_copy_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    same_family: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let (dst_stage, dst_access) = if same_family {
        (
            vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
        )
    } else {
        (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
    };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .new_layout(vk::ImageLayout::VIDEO_DECODE_DST_KHR)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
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

/// The setup reference slot's std reference info for the current picture (frame
/// picture: both field flags set), mirroring the picture-info POC pair.
fn build_setup_reference_info(
    frame_num: u32,
    poc: i32,
    delta_poc_bottom: i32,
    used_for_long_term_reference: bool,
) -> StdVideoDecodeH264ReferenceInfo {
    let mut flags = unsafe { std::mem::zeroed::<StdVideoDecodeH264ReferenceInfoFlags>() };
    // A progressive frame picture has both field flags clear (see the reference-slot
    // builder above); both set would mean an interlaced complementary field pair.
    flags.set_used_for_long_term_reference(u32::from(used_for_long_term_reference));
    flags.set_is_non_existing(0);
    StdVideoDecodeH264ReferenceInfo {
        flags,
        FrameNum: frame_num as u16,
        reserved: 0,
        PicOrderCnt: [poc, poc + delta_poc_bottom],
    }
}

/// A probed format's optimal-tiling features (`VkFormatProperties2`):
/// the authoritative usage support for the OPTIMAL images created here.
///
/// # Safety
/// `physical` must belong to `instance`.
pub(super) unsafe fn format_optimal_features(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    format: vk::Format,
) -> vk::FormatFeatureFlags {
    // SAFETY: Caller guarantees `physical` belongs to `instance`.
    unsafe {
        let mut props = vk::FormatProperties2::default();
        instance.get_physical_device_format_properties2(physical, format, &mut props);
        props.format_properties.optimal_tiling_features
    }
}

/// One probed `VkVideoFormatPropertiesKHR` entry as a log line: format,
/// type/tiling, usage, create flags, component mapping, and the format's
/// optimal-tiling features — the full record per role, so a role-list
/// divergence (a DPB-role entry the DST role lacks, or vice versa) or a
/// feature the enum alone cannot show is visible in the probe log.
/// Diagnostic only.
///
/// # Safety
/// `physical` must belong to `instance`.
pub(super) unsafe fn describe_video_format_entry(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    entry: &vk::VideoFormatPropertiesKHR<'_>,
) -> String {
    // SAFETY: Caller guarantees `physical` belongs to `instance`.
    let features = unsafe { format_optimal_features(instance, physical, entry.format) };
    format!(
        "format={} type={} tiling={} usage=0x{:x} create_flags=0x{:x} \
         mapping={} optimal_features=0x{:x}",
        entry.format.as_raw(),
        entry.image_type.as_raw(),
        entry.image_tiling.as_raw(),
        entry.image_usage_flags.as_raw(),
        entry.image_create_flags.as_raw(),
        describe_component_mapping(entry.component_mapping),
        features.as_raw(),
    )
}

/// A `VkComponentMapping` as `r/g/b/a` swizzle raw values, for the probe log.
pub(super) fn describe_component_mapping(mapping: vk::ComponentMapping) -> String {
    format!(
        "r={} g={} b={} a={}",
        mapping.r.as_raw(),
        mapping.g.as_raw(),
        mapping.b.as_raw(),
        mapping.a.as_raw()
    )
}

/// The first memory type in `bits` carrying every flag in `required`.
pub(super) fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&index| {
        bits & (1 << index) != 0
            && props.memory_types[index as usize]
                .property_flags
                .contains(required)
    })
}

/// Probes one physical device for H.264 decode (see [`probe_device_general`]).
///
/// # Safety
/// `physical` must belong to `instance`; both must outlive the call.
unsafe fn probe_device(
    instance: &ash::Instance,
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    params: &CodecParams,
    coded: &vk::Extent2D,
) -> Result<Option<(u32, Probe)>> {
    // SAFETY: Caller guarantees `physical` belongs to `instance`.
    unsafe {
        let (profile, mut usage_info, mut h264_profile) = video_profile(params);
        let profile = profile
            .push_next(&mut usage_info)
            .push_next(&mut h264_profile);
        probe_device_general(
            instance,
            instance_fns,
            physical,
            &profile,
            vk::VideoCodecOperationFlagsKHR::DECODE_H264,
            c"VK_KHR_video_decode_h264",
            coded,
        )
    }
}

/// Probes one physical device for one codec's decode: the video-queue extensions
/// (including this codec's `VK_KHR_video_decode_*`), a decode queue family advertising
/// `operation`, and the capability answers for `profile`. `None` when the device has no
/// decode family for the codec at all (the caller logs each candidate's caps when it does).
/// The H.264 wrapper above is this probe with the H.264 profile/extension, unchanged.
///
/// # Safety
/// `physical` must belong to `instance`; both must outlive the call.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn probe_device_general(
    instance: &ash::Instance,
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    profile: &vk::VideoProfileInfoKHR<'_>,
    operation: vk::VideoCodecOperationFlagsKHR,
    codec_extension: &CStr,
    coded: &vk::Extent2D,
) -> Result<Option<(u32, Probe)>> {
    // SAFETY: Caller guarantees `physical` belongs to `instance`.
    unsafe {
        let listed = instance
            .enumerate_device_extension_properties(physical)
            .unwrap_or_default();
        let has = |name: &CStr| {
            listed
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(name))
        };
        let required: [&CStr; 3] = [
            c"VK_KHR_video_queue",
            c"VK_KHR_video_decode_queue",
            codec_extension,
        ];
        if !required.iter().all(|name| has(name)) {
            return Ok(None);
        }
        let name = instance
            .get_physical_device_properties(physical)
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let families = queue_families(instance, physical);
        // A decode family advertising `queueCount` 0 can never carry a submit:
        // refuse it visibly (logged here) and keep looking for a usable one.
        for (index, &(flags, caps, count)) in families.iter().enumerate() {
            if count == 0
                && flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR)
                && caps.contains(operation)
            {
                eprintln!(
                    "nightjar vk_decode probe: {name:?} family {index} advertises video decode \
                     for operation {:#x} with queueCount 0; refusing it",
                    operation.as_raw()
                );
            }
        }
        let Some(family) = pick_decode_family(&families, operation) else {
            return Ok(None);
        };
        let queue_count = families[family as usize].2;
        let is_h265 = operation == vk::VideoCodecOperationFlagsKHR::DECODE_H265;
        // AV1 (the `vk_decode_av1` rung): its own caps struct, chained exactly
        // like the H.265 one; H.264/H.265 queries are unchanged.
        let is_av1 = operation == vk::VideoCodecOperationFlagsKHR::DECODE_AV1;
        let mut decode_caps = vk::VideoDecodeCapabilitiesKHR::default();
        let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut h265_caps = vk::VideoDecodeH265CapabilitiesKHR::default();
        let mut av1_caps = vk::VideoDecodeAV1CapabilitiesKHR::default();
        let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut decode_caps);
        caps = if is_h265 {
            caps.push_next(&mut h265_caps)
        } else if is_av1 {
            caps.push_next(&mut av1_caps)
        } else {
            caps.push_next(&mut h264_caps)
        };
        let result =
            (instance_fns.get_physical_device_video_capabilities_khr)(physical, profile, &mut caps);
        if result != vk::Result::SUCCESS {
            eprintln!(
                "nightjar vk_decode probe: {name:?} refuses a capability query for this \
                 profile ({result}); decode_flags unknown"
            );
            return unsupported(format!(
                "{name:?} does not answer decode capabilities for operation {:#x} ({result})",
                operation.as_raw()
            ));
        }
        let _ = coded;
        // Copy the chained answers out before `caps` (which holds the &mut chains) dies.
        let max_dpb_slots = caps.max_dpb_slots;
        let max_active_reference_pictures = caps.max_active_reference_pictures;
        let min_coded = caps.min_coded_extent;
        let max_coded = caps.max_coded_extent;
        let granularity = caps.picture_access_granularity;
        let min_bitstream_offset_alignment = caps.min_bitstream_buffer_offset_alignment;
        let min_bitstream_size_alignment = caps.min_bitstream_buffer_size_alignment;
        let std_header = caps.std_header_version;
        let capability_flags = caps.flags;
        let decode_flags = decode_caps.flags;
        let codec_max_level_idc = if is_h265 {
            h265_caps.max_level_idc
        } else if is_av1 {
            av1_caps.max_level
        } else {
            h264_caps.max_level_idc
        };
        let field_offset_granularity = if is_h265 || is_av1 {
            vk::Offset2D { x: 0, y: 0 }
        } else {
            h264_caps.field_offset_granularity
        };
        Ok(Some((
            family,
            Probe {
                device_name: name,
                queue_family: family,
                queue_count,
                decode_flags,
                capability_flags,
                max_dpb_slots,
                max_active_reference_pictures,
                min_coded,
                max_coded,
                granularity,
                min_bitstream_offset_alignment,
                min_bitstream_size_alignment,
                std_header_version: std_header.spec_version,
                std_header_name: std_header
                    .extension_name_as_c_str()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                std_header,
                codec_max_level_idc,
                field_offset_granularity,
            },
        )))
    }
}

/// Each queue family's flags, video codec operations and `queueCount` (the
/// `vulkan_video` pattern, replicated because that helper is crate-private to
/// its module).
///
/// # Safety
/// `device` must be a physical device of `instance`.
pub(super) unsafe fn queue_families(
    instance: &ash::Instance,
    device: vk::PhysicalDevice,
) -> Vec<(vk::QueueFlags, vk::VideoCodecOperationFlagsKHR, u32)> {
    // SAFETY: Caller guarantees `device` belongs to `instance`.
    unsafe {
        let count = instance.get_physical_device_queue_family_properties2_len(device);
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
        let mut families: Vec<_> = video
            .iter_mut()
            .map(|video| vk::QueueFamilyProperties2::default().push_next(video))
            .collect();
        instance.get_physical_device_queue_family_properties2(device, &mut families);
        let props: Vec<_> = families
            .iter()
            .map(|family| {
                (
                    family.queue_family_properties.queue_flags,
                    family.queue_family_properties.queue_count,
                )
            })
            .collect();
        drop(families);
        props
            .into_iter()
            .zip(video.iter().map(|video| video.video_codec_operations))
            .map(|((flags, queue_count), operations)| (flags, operations, queue_count))
            .collect()
    }
}

/// The first family with a graphics or transfer queue (the verify copy submits there);
/// `decode_family` when none exists (the copy then submits on the decode queue itself).
///
/// # Safety
/// `device` must be a physical device of `instance`.
pub(super) unsafe fn copy_queue_family(
    instance: &ash::Instance,
    device: vk::PhysicalDevice,
    decode_family: u32,
) -> u32 {
    // SAFETY: Caller guarantees `device` belongs to `instance`.
    unsafe {
        queue_families(instance, device)
            .iter()
            .position(|&(flags, _, _)| {
                flags.contains(vk::QueueFlags::GRAPHICS) || flags.contains(vk::QueueFlags::TRANSFER)
            })
            .map_or(decode_family, |index| index as u32)
    }
}

/// The `VkVideoProfileInfoKHR` chain for `params`: codec, 4:2:0, bit depths from
/// the SPS, progressive layout for frame pictures. Returns the usage-hints and
/// H.264 profile structs alongside the profile so every caller keeps the whole
/// chain alive: chain them (then the usage struct) via
/// `profile.push_next(&mut usage).push_next(&mut h264_profile)`, mirroring
/// FFmpeg (`libavcodec/vulkan_decode.c:789-794` in master:
/// `VK_VIDEO_DECODE_USAGE_DEFAULT_KHR` hints in a `VkVideoDecodeUsageInfoKHR`
/// between the profile and the codec profile struct). The chained profile is
/// what the caps query, format query, session create and picture-image
/// creation all consume.
fn video_profile(
    params: &CodecParams,
) -> (
    vk::VideoProfileInfoKHR<'static>,
    vk::VideoDecodeUsageInfoKHR<'static>,
    vk::VideoDecodeH264ProfileInfoKHR<'static>,
) {
    let depth = |bit_depth: u8| match bit_depth {
        8 => vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
        10 => vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
        _ => vk::VideoComponentBitDepthFlagsKHR::empty(),
    };
    let h264 = params.h264.as_ref();
    let picture_layout = match h264 {
        Some(h264) if h264.frame_mbs_only_flag => {
            vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE
        }
        _ => {
            vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE
                | vk::VideoDecodeH264PictureLayoutFlagsKHR::INTERLACED_INTERLEAVED_LINES
                | vk::VideoDecodeH264PictureLayoutFlagsKHR::INTERLACED_SEPARATE_PLANES
        }
    };
    (
        vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(depth(params.bit_depth_luma))
            .chroma_bit_depth(depth(params.bit_depth_chroma)),
        vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::DEFAULT),
        vk::VideoDecodeH264ProfileInfoKHR::default()
            .std_profile_idc(params.profile_idc)
            .picture_layout(picture_layout),
    )
}

/// The driver's formats for `profile` under `usage`, or an error to surface verbatim.
///
/// # Safety
/// `physical` must belong to the instance behind `instance_fns`.
pub(super) unsafe fn video_formats_for_profile(
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    profile: &vk::VideoProfileInfoKHR<'_>,
    usage: vk::ImageUsageFlags,
) -> Result<Vec<vk::VideoFormatPropertiesKHR<'static>>> {
    // SAFETY: Caller guarantees `physical` belongs to the fns' instance.
    unsafe {
        let mut list =
            vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(profile));
        let info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
            .image_usage(usage)
            .push_next(&mut list);
        let get = instance_fns.get_physical_device_video_format_properties_khr;
        let mut count = 0u32;
        let mut result = get(physical, &info, &mut count, ptr::null_mut());
        let mut formats = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
        if result == vk::Result::SUCCESS {
            result = get(physical, &info, &mut count, formats.as_mut_ptr());
        }
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return Err(VkDecodeError::Vulkan(result));
        }
        formats.truncate(count as usize);
        Ok(formats)
    }
}

/// The driver's formats for `profile` under `usage` for one probe role, or an
/// empty list when the driver refuses that usage query with
/// `ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR`: an unsupported usage for one role
/// leaves that role unfilled — refused as unsupported by the caller when the
/// role is required — and never aborts the probe for the other roles or
/// modes. Every other error surfaces verbatim.
///
/// # Safety
/// `physical` must belong to the instance behind `instance_fns`.
unsafe fn video_formats_for_role(
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    profile: &vk::VideoProfileInfoKHR<'_>,
    usage: vk::ImageUsageFlags,
    role: &str,
) -> Result<Vec<vk::VideoFormatPropertiesKHR<'static>>> {
    // SAFETY: Caller guarantees `physical` belongs to the fns' instance.
    unsafe {
        match video_formats_for_profile(instance_fns, physical, profile, usage) {
            Ok(formats) => Ok(formats),
            Err(error) if format_query_usage_not_supported(&error) => {
                eprintln!(
                    "nightjar vk_decode probe: {role} format query refused ({error}); \
                     treating it as no format for that role"
                );
                Ok(Vec::new())
            }
            Err(error) => Err(error),
        }
    }
}

/// Picks the DPB format and (by mode) output format for a probed device, preferring
/// `Distinct` when the caps allow it and a sampled output format exists, else `Coincide`
/// when the caps allow coincident DPB sampling. `None` is the typed-unsupported outcome.
///
/// # Safety
/// `physical` must belong to the instance behind `instance_fns`.
unsafe fn probe_formats(
    instance: &ash::Instance,
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    params: &CodecParams,
    decode_flags: vk::VideoDecodeCapabilityFlagsKHR,
) -> Result<
    Option<(
        vk::VideoFormatPropertiesKHR<'static>,
        vk::VideoFormatPropertiesKHR<'static>,
        OutputMode,
    )>,
> {
    // SAFETY: Caller guarantees `physical` belongs to the fns' instance.
    unsafe {
        let (profile, mut usage_info, mut h264_profile) = video_profile(params);
        let profile = profile
            .push_next(&mut usage_info)
            .push_next(&mut h264_profile);
        probe_formats_for_profile(instance, instance_fns, physical, &profile, decode_flags)
    }
}

/// The two-plane format a probed `profile`'s chroma and depths require: 4:2:0 at
/// 8 bits takes [`PREFERRED_FORMAT`], at 10 bits [`PREFERRED_FORMAT_10BIT`]; 4:4:4
/// takes the [`PREFERRED_FORMAT_444`] / [`PREFERRED_FORMAT_444_10BIT`] pair (the
/// sessions build the profile's `chromaSubsampling` from the stream's chroma, so a
/// 4:4:4 stream probes for — and only accepts — the 4:4:4 two-plane formats, never
/// a 4:2:0 substitute). Every other chroma (4:2:2, mono, absent) and every other
/// depth pairing (including an empty depth flags word) has no sampler-visible
/// format, so the probe refuses it as unsupported rather than picking a format
/// the presenter cannot draw.
fn preferred_format_for_profile(profile: &vk::VideoProfileInfoKHR<'_>) -> Option<vk::Format> {
    let depth8 = vk::VideoComponentBitDepthFlagsKHR::TYPE_8;
    let depth10 = vk::VideoComponentBitDepthFlagsKHR::TYPE_10;
    let (eight, ten) = if profile.chroma_subsampling == vk::VideoChromaSubsamplingFlagsKHR::TYPE_420
    {
        (PREFERRED_FORMAT, PREFERRED_FORMAT_10BIT)
    } else if profile.chroma_subsampling == vk::VideoChromaSubsamplingFlagsKHR::TYPE_444 {
        (PREFERRED_FORMAT_444, PREFERRED_FORMAT_444_10BIT)
    } else {
        return None;
    };
    if profile.luma_bit_depth == depth8 && profile.chroma_bit_depth == depth8 {
        Some(eight)
    } else if profile.luma_bit_depth == depth10 && profile.chroma_bit_depth == depth10 {
        Some(ten)
    } else {
        None
    }
}

/// An owned copy of a probed format's properties: the full record rides along because
/// `image_create_flags` is a must-include set for images of the format (dropping them
/// faults some drivers).
fn owned_format_properties(
    format: &vk::VideoFormatPropertiesKHR<'_>,
) -> vk::VideoFormatPropertiesKHR<'static> {
    vk::VideoFormatPropertiesKHR {
        format: format.format,
        component_mapping: format.component_mapping,
        image_create_flags: format.image_create_flags,
        image_type: format.image_type,
        image_tiling: format.image_tiling,
        image_usage_flags: format.image_usage_flags,
        ..Default::default()
    }
}

/// The probed format that is exactly `preferred` carrying `required` usage, or `None`:
/// the sampled output (and a coincident DPB/output image) must be the two-plane format
/// of the profile's depth, so a driver whose caps list lacks it is refused as
/// unsupported here instead of producing a picture the presenter cannot sample.
fn pick_preferred_format(
    formats: &[vk::VideoFormatPropertiesKHR<'_>],
    required: vk::ImageUsageFlags,
    preferred: vk::Format,
) -> Option<vk::VideoFormatPropertiesKHR<'static>> {
    formats
        .iter()
        .find(|format| {
            format.format == preferred
                && picture_image_shape(format)
                && format.image_usage_flags.contains(required)
        })
        .map(owned_format_properties)
}

/// Whether a probed format describes the 2D optimal-tiling images the session and the
/// presenter create: the spec requires `VkImageCreateInfo` to match the format
/// properties' `imageType`/`imageTiling`, and every later stage here assumes them.
fn picture_image_shape(format: &vk::VideoFormatPropertiesKHR<'_>) -> bool {
    format.image_type == vk::ImageType::TYPE_2D && format.image_tiling == vk::ImageTiling::OPTIMAL
}

/// [`probe_formats`] for an already-built `profile` (the HEVC/AV1 sessions' open).
///
/// # Safety
/// `physical` must belong to `instance` (and to the instance behind
/// `instance_fns`).
pub(super) unsafe fn probe_formats_for_profile(
    instance: &ash::Instance,
    instance_fns: &ash::khr::video_queue::InstanceFn,
    physical: vk::PhysicalDevice,
    profile: &vk::VideoProfileInfoKHR<'_>,
    decode_flags: vk::VideoDecodeCapabilityFlagsKHR,
) -> Result<
    Option<(
        vk::VideoFormatPropertiesKHR<'static>,
        vk::VideoFormatPropertiesKHR<'static>,
        OutputMode,
    )>,
> {
    // SAFETY: Caller guarantees `physical` belongs to the fns' instance.
    unsafe {
        // One usage query per role, mirroring FFmpeg's format selection
        // (`libavcodec/vulkan_decode.c:1050-1056` in master): a dedicated DPB
        // is probed with `VIDEO_DECODE_DPB` alone, the distinct output
        // separately with `VIDEO_DECODE_DST` (plus `TRANSFER_SRC | SAMPLED`),
        // and only the coincident mode — one image serving every role at
        // once — combines them. A combined `DPB | DST` query for the DPB
        // role made AMD refuse the whole probe with
        // `ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR` even though the usages are
        // supported individually; a refused query now degrades to "no format
        // for that role" (see `video_formats_for_role`) instead of aborting
        // the probe. DST support on a DPB image is verified through the
        // format-features query at session open, not through this probe.
        let dpb_usage = dpb_format_query_usage();
        let sampled = output_format_query_usage();
        let coincide_usage = coincide_format_query_usage();
        // The DPB pick prefers the two-plane format of the profile's depth, then any
        // format carrying the required usage (a DPB image is never presented, so its
        // format may differ) — the full properties ride along (see
        // `owned_format_properties`). The output picks are strict instead
        // (`pick_preferred_format`): a leased output, or a coincident image serving as
        // one, must be exactly that format or the presenter cannot sample it, so a caps
        // list without it ends here as unsupported (`Ok(None)` below).
        let preferred = preferred_format_for_profile(profile);
        let pick = |formats: &[vk::VideoFormatPropertiesKHR], required: vk::ImageUsageFlags| {
            formats
                .iter()
                .find(|format| {
                    preferred == Some(format.format)
                        && picture_image_shape(format)
                        && format.image_usage_flags.contains(required)
                })
                .or_else(|| {
                    formats.iter().find(|format| {
                        picture_image_shape(format) && format.image_usage_flags.contains(required)
                    })
                })
                .map(owned_format_properties)
        };
        let pick_output = |formats: &[vk::VideoFormatPropertiesKHR],
                           required: vk::ImageUsageFlags| {
            preferred.and_then(|want| pick_preferred_format(formats, required, want))
        };
        let distinct_cap =
            decode_flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT);
        let coincide_cap =
            decode_flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        if distinct_cap {
            let dpb = video_formats_for_role(instance_fns, physical, profile, dpb_usage, "DPB")?;
            let out = video_formats_for_role(instance_fns, physical, profile, sampled, "output")?;
            if let (Some(dpb_props), Some(out_props)) =
                (pick(&dpb, dpb_usage), pick_output(&out, sampled))
            {
                // Per-role caps lists: the picked enums alone cannot show a
                // role-list divergence (a DPB-role entry the DST role lacks,
                // or vice versa), so print every probed entry per role in
                // full (format, create flags, optimal features included).
                for entry in &dpb {
                    eprintln!(
                        "nightjar vk_decode probe: DISTINCT dpb entry: {}",
                        describe_video_format_entry(instance, physical, entry)
                    );
                }
                for entry in &out {
                    eprintln!(
                        "nightjar vk_decode probe: DISTINCT output entry: {}",
                        describe_video_format_entry(instance, physical, entry)
                    );
                }
                eprintln!(
                    "nightjar vk_decode probe: DISTINCT picked dpb_format={} dpb_usage=0x{:x} \
                     dpb_mapping={} output_format={} output_usage=0x{:x} output_mapping={}",
                    dpb_props.format.as_raw(),
                    dpb_props.image_usage_flags.as_raw(),
                    describe_component_mapping(dpb_props.component_mapping),
                    out_props.format.as_raw(),
                    out_props.image_usage_flags.as_raw(),
                    describe_component_mapping(out_props.component_mapping),
                );
                return Ok(Some((dpb_props, out_props, OutputMode::Distinct)));
            }
            eprintln!("nightjar vk_decode probe: DISTINCT advertised but no sampled output format");
            for entry in &dpb {
                eprintln!(
                    "nightjar vk_decode probe: DISTINCT dpb entry: {}",
                    describe_video_format_entry(instance, physical, entry)
                );
            }
            for entry in &out {
                eprintln!(
                    "nightjar vk_decode probe: DISTINCT output entry: {}",
                    describe_video_format_entry(instance, physical, entry)
                );
            }
        }
        if coincide_cap {
            let sampled_formats = video_formats_for_role(
                instance_fns,
                physical,
                profile,
                coincide_usage,
                "coincide",
            )?;
            if let Some(props) = pick_output(&sampled_formats, coincide_usage) {
                for entry in &sampled_formats {
                    eprintln!(
                        "nightjar vk_decode probe: COINCIDE entry: {}",
                        describe_video_format_entry(instance, physical, entry)
                    );
                }
                eprintln!(
                    "nightjar vk_decode probe: COINCIDE picked format={} usage=0x{:x} \
                     mapping={}",
                    props.format.as_raw(),
                    props.image_usage_flags.as_raw(),
                    describe_component_mapping(props.component_mapping),
                );
                return Ok(Some((props, props, OutputMode::Coincide)));
            }
            eprintln!(
                "nightjar vk_decode probe: COINCIDE advertised but no sampled DPB format \
                 (formats: {:?})",
                sampled_formats
                    .iter()
                    .map(|f| f.format.as_raw())
                    .collect::<Vec<_>>()
            );
        }
        if !distinct_cap && !coincide_cap {
            eprintln!(
                "nightjar vk_decode probe: decode_flags 0x{:x} allow neither DISTINCT nor COINCIDE",
                decode_flags.as_raw()
            );
        }
        Ok(None)
    }
}

/// Allocates the host-visible bitstream staging buffer and returns it mapped.
///
/// # Safety
/// Handles are made on `device`; the caller frees them (this session's Drop does).
pub(super) unsafe fn make_bitstream_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    capacity: usize,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    // SAFETY: Caller guarantees the device/mem_props pairing.
    unsafe {
        let buffer = device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(capacity as u64)
                .usage(
                    vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let requirements = device.get_buffer_memory_requirements(buffer);
        let Some(memory_type) = find_memory_type(
            mem_props,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) else {
            device.destroy_buffer(buffer, None);
            return unsupported("no host-visible memory type for the bitstream buffer");
        };
        let memory = match device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type),
            None,
        ) {
            Ok(memory) => memory,
            Err(e) => {
                device.destroy_buffer(buffer, None);
                return Err(VkDecodeError::Vulkan(e));
            }
        };
        if let Err(e) = device.bind_buffer_memory(buffer, memory, 0) {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
            return Err(VkDecodeError::Vulkan(e));
        }
        let mapped = match device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        {
            Ok(mapped) => mapped,
            Err(e) => {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                return Err(VkDecodeError::Vulkan(e));
            }
        };
        Ok((buffer, memory, mapped.cast::<u8>()))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: every handle below was made by this session and is freed exactly once,
        // in reverse creation order. Quiescence uses the same bounded waits as the
        // submit path: an unbounded device_wait_idle here would hang Drop forever on
        // a wedged GPU (the failure mode this module exists next to) — on timeout we
        // proceed and destroy anyway; a wedged device is lost either way.
        if RingTracker::drop_should_wait_timeline(self.signalled) {
            let _ = self.wait_timeline(self.signalled);
        }
        if self.fence_in_flight.load(Ordering::Acquire) {
            let _ = self.wait_fence();
        }
        let _ = self.drain_ring();
        unsafe {
            // Ring slots (bitstream buffer/fence per slot; command buffers
            // freed together below). The open-time bitstream fields were
            // moved into slot 0 at open, so they are null here unless the
            // ring never built — destroy those only when present.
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
            // DPB images are session-owned and die here (their `PictureSlot` drops
            // destroy the handles); free output slots likewise. Leased output slots
            // are not in the pool — they survive with their leases, and their images,
            // the timeline semaphore and (for an owned session) the device are
            // destroyed by their guards when the last lease drops.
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
            // The timeline semaphore is destroyed by `semaphore_guard` when its last
            // output slot drops — not here, under a possibly-live lease.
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
            // Device and instance are destroyed by `device_guard` when its last `Arc`
            // drops (after this session's other handles above and after any surviving
            // lease's slot); a shared session's guard destroys neither — the lender
            // owns its instance and device.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_bench::H264_CLIP;
    use crate::native_decode::{Codec, Parser};

    fn first_picture() -> (Vec<u8>, PictureInfo) {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let au = clip.samples[0].clone();
        let mut parser = Parser::new();
        let info = parser.parse_access_unit(Codec::H264, &au).unwrap();
        (au, info)
    }

    #[test]
    fn std_level_idc_maps_the_sps_values() {
        assert_eq!(std_level_idc(10), Some(0));
        assert_eq!(std_level_idc(42), Some(12));
        assert_eq!(std_level_idc(60), Some(16));
        assert_eq!(std_level_idc(61), Some(17));
        assert_eq!(std_level_idc(62), Some(18));
        assert_eq!(std_level_idc(99), None);
        assert_eq!(std_level_idc(0), None);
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
    fn ring_tracker_confirms_only_the_signalled_prefix() {
        // Async ring accounting: submits acknowledge in order, confirmation
        // advances only over the signalled prefix (an un-signalled oldest
        // fence blocks later ones), and the slot rotation frees slot 0 for
        // the fourth submit once the first confirms — the wrap the submit
        // path bounded-waits on.
        let mut tracker = RingTracker::new();
        assert_eq!(tracker.next_slot(), 0);
        assert_eq!(tracker.confirmed(), 0);
        tracker.record_submit(1, tracker.next_slot());
        tracker.record_submit(2, tracker.next_slot());
        tracker.record_submit(3, tracker.next_slot());
        assert_eq!(tracker.outstanding_len(), DECODE_RING_DEPTH);
        assert_eq!(tracker.next_slot(), 0, "ring wrapped to slot 0");
        assert_eq!(tracker.front(), Some((1, 0)));

        // Nothing signalled yet: confirmation does not move on submits alone.
        assert_eq!(tracker.advance(&[false, true, true]), 0);
        assert_eq!(tracker.outstanding_len(), 3);
        // Oldest signalled, rest not: exactly one confirms.
        assert_eq!(tracker.advance(&[true, false, true]), 1);
        assert_eq!(tracker.front(), Some((2, 1)));
        // The wrap submit reuses the freed slot 0.
        tracker.record_submit(4, tracker.next_slot());
        assert_eq!(tracker.front(), Some((2, 1)));
        assert_eq!(tracker.next_slot(), 1);
        // All remaining signal, in order: confirmation catches up fully.
        assert_eq!(tracker.advance(&[true, true, true]), 4);
        assert_eq!(tracker.outstanding_len(), 0);
        assert!(tracker.outstanding_slots().is_empty());
        assert!(!RingTracker::drop_should_wait_timeline(0));
        assert!(RingTracker::drop_should_wait_timeline(1));
    }

    #[test]
    fn ring_tracker_outstanding_slots_excludes_never_submitted_slots() {
        let mut tracker = RingTracker::new();
        assert!(tracker.outstanding_slots().is_empty());
        tracker.record_submit(1, tracker.next_slot());
        assert_eq!(tracker.outstanding_slots(), vec![0]);
        tracker.record_submit(2, tracker.next_slot());
        assert_eq!(tracker.outstanding_slots(), vec![0, 1]);
        tracker.advance(&[true]);
        assert_eq!(tracker.outstanding_slots(), vec![1]);
    }

    #[test]
    fn setup_reference_info_carries_the_current_picture() {
        let info = build_setup_reference_info(0x1234, 12, -2, true);
        assert_eq!(info.FrameNum, 0x1234);
        assert_eq!(info.PicOrderCnt, [12, 10]);
        assert_eq!(
            (info.flags.top_field_flag(), info.flags.bottom_field_flag()),
            (0, 0),
            "a progressive frame picture is not a field pair"
        );
        assert_eq!(info.flags.used_for_long_term_reference(), 1);
        assert_eq!(info.flags.is_non_existing(), 0);
        let short_term = build_setup_reference_info(3, 4, 0, false);
        assert_eq!(short_term.PicOrderCnt, [4, 4]);
        assert_eq!(short_term.flags.used_for_long_term_reference(), 0);
    }

    #[test]
    fn coded_extent_rounds_up_to_granularity_within_caps() {
        let extent = |width, height| vk::Extent2D { width, height };
        let pair = |e: &vk::Extent2D| (e.width, e.height);
        let aligned = align_coded_extent(
            &extent(1919, 1079),
            &extent(16, 16),
            &extent(64, 64),
            &extent(4096, 2160),
        )
        .unwrap();
        assert_eq!(pair(&aligned), (1920, 1088), "rounded up per dimension");
        // Granularity 0 reads as 1 (no rounding).
        assert_eq!(
            pair(
                &align_coded_extent(
                    &extent(1919, 1079),
                    &extent(0, 0),
                    &extent(64, 64),
                    &extent(4096, 2160),
                )
                .unwrap()
            ),
            (1919, 1079)
        );
        // Aligned past the driver's maximum refuses visibly.
        assert!(
            align_coded_extent(
                &extent(4088, 64),
                &extent(16, 16),
                &extent(64, 64),
                &extent(4096, 2160),
            )
            .is_ok()
        );
        assert!(
            align_coded_extent(
                &extent(4097, 64),
                &extent(16, 16),
                &extent(64, 64),
                &extent(4096, 2160),
            )
            .is_err(),
            "aligned past max_coded refuses"
        );
        assert!(
            align_coded_extent(
                &extent(32, 64),
                &extent(16, 16),
                &extent(64, 64),
                &extent(4096, 2160),
            )
            .is_err(),
            "aligned below min_coded refuses"
        );
    }

    #[test]
    fn dpb_slot_cap_keeps_outputs_below_the_presenter_wrap_limit() {
        // The presenter wraps at most 64 images (WRAPPED_LIMIT); a session at the
        // cap creates slots + 2 outputs, which must stay strictly below it.
        assert_eq!(dpb_slot_cap(u32::MAX), MAX_DPB_SLOTS);
        assert_eq!(dpb_slot_cap(0), 1);
        assert_eq!(dpb_slot_cap(30), 30);
        let outputs = output_image_count(dpb_slot_cap(u32::MAX));
        assert_eq!(outputs, 62);
        assert!(
            outputs < 64,
            "outputs {outputs} must stay below WRAPPED_LIMIT 64"
        );
    }

    #[test]
    fn begin_reference_slots_append_the_setup_slot_inactive_unless_active() {
        use ash::vk::Handle as _;
        let resource = |view| vk::VideoPictureResourceInfoKHR::default().image_view_binding(view);
        let (view_a, view_b, view_setup) = (
            vk::ImageView::from_raw(0xA),
            vk::ImageView::from_raw(0xB),
            vk::ImageView::from_raw(0xC),
        );
        fn slot<'a>(
            index: i32,
            resource: &'a vk::VideoPictureResourceInfoKHR<'a>,
        ) -> vk::VideoReferenceSlotInfoKHR<'a> {
            vk::VideoReferenceSlotInfoKHR::default()
                .slot_index(index)
                .picture_resource(resource)
        }
        let resources = [resource(view_a), resource(view_b), resource(view_setup)];
        let active = [slot(1, &resources[0]), slot(2, &resources[1])];
        let marker = 0u8;
        let mut setup = slot(3, &resources[2]);
        setup.p_next = ptr::from_ref(&marker).cast_mut().cast();
        // Not active yet: appended last, inactive (-1), same resource.
        let appended = begin_reference_slots(&active, setup);
        assert_eq!(
            appended.iter().map(|s| s.slot_index).collect::<Vec<_>>(),
            [1, 2, -1],
            "the setup slot joins the coding scope inactive"
        );
        assert!(
            ptr::eq(appended[2].p_picture_resource, &resources[2]),
            "the appended slot keeps the setup picture's resource"
        );
        assert_eq!(resources[2].image_view_binding, view_setup);
        assert_eq!(
            appended[2].p_next, setup.p_next,
            "the inactive copy keeps the setup DPB-slot-info chain (FFmpeg \
             vulkan_h264.c:146-152,492 — never nulled)"
        );
        assert!(!appended[2].p_next.is_null(), "inactive p_next stays valid");
        // Already active: no duplicate, active list unchanged.
        let already = [slot(1, &resources[0]), setup];
        let unchanged = begin_reference_slots(&already, setup);
        assert_eq!(
            unchanged.iter().map(|s| s.slot_index).collect::<Vec<_>>(),
            [1, 3],
            "an active setup slot is not duplicated"
        );
        // Empty active list: the setup slot alone, inactive.
        let alone = begin_reference_slots(&[], setup);
        assert_eq!(alone.len(), 1);
        assert_eq!(alone[0].slot_index, -1);
    }

    #[test]
    fn layered_dpb_follows_ffmpeg_distinct_without_separate_references() {
        let distinct = vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT;
        let coincide = vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE;
        let separate = vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES;
        let none = vk::VideoCapabilityFlagsKHR::empty();
        // FFmpeg vulkan_decode.c:1047-1048: layered iff dedicated (DISTINCT)
        // and SEPARATE_REFERENCE_IMAGES is absent.
        assert!(
            layered_dpb_required(none, distinct),
            "distinct, no separate -> layered"
        );
        assert!(
            !layered_dpb_required(separate, distinct),
            "distinct with separate reference images -> per-slot images"
        );
        assert!(
            !layered_dpb_required(none, coincide),
            "coincide-only never layers (FFmpeg forces layered_dpb = 0)"
        );
        assert!(
            layered_dpb_required(none, distinct | coincide),
            "distinct advertised alongside coincide still layers without separate"
        );
        assert!(
            !layered_dpb_required(separate, distinct | coincide),
            "separate advertised -> never layered"
        );
        assert!(
            !layered_dpb_required(none, vk::VideoDecodeCapabilityFlagsKHR::empty()),
            "no mode advertised -> not layered"
        );
    }

    #[test]
    fn level_above_the_caps_maximum_refuses() {
        // Level 4.2 (idc 42, std 12) vs caps max 4.1 (std 11): refuses.
        assert!(h264_level_exceeds_caps(42, 11));
        assert!(!h264_level_exceeds_caps(42, 12), "equal level opens");
        assert!(!h264_level_exceeds_caps(40, 12));
        assert!(h264_level_exceeds_caps(62, 18 - 1));
        assert!(!h264_level_exceeds_caps(62, 18));
        // Unmapped levels are BadParams in build(), not a caps refusal here.
        assert!(!h264_level_exceeds_caps(99, 0));
    }

    #[test]
    fn poc_cycle_requires_matching_offsets() {
        assert!(poc_offsets_valid(0, 0));
        assert!(poc_offsets_valid(0, 3), "cycle 0 carries no requirement");
        assert!(poc_offsets_valid(2, 2));
        assert!(!poc_offsets_valid(2, 1), "short offsets refuse");
        assert!(!poc_offsets_valid(2, 0), "null-from-empty refuses");
        assert!(!poc_offsets_valid(1, 2), "long offsets refuse");
    }

    #[test]
    fn poc_mismatch_refuses_std_params_build() {
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        let h264 = params.h264.as_mut().unwrap();
        h264.num_ref_frames_in_pic_order_cnt_cycle = 2;
        h264.offset_for_ref_frame.clear();
        assert!(
            matches!(
                OwnedStdParams::build(&params),
                Err(VkDecodeError::BadParams(_))
            ),
            "nonzero cycle with no offsets refuses instead of a null pointer"
        );
        // Matching offsets build again.
        let h264 = params.h264.as_mut().unwrap();
        h264.offset_for_ref_frame = vec![0, 0];
        assert!(OwnedStdParams::build(&params).is_ok());
    }

    #[test]
    fn decode_family_pick_skips_zero_queue_count() {
        let decode = vk::QueueFlags::VIDEO_DECODE_KHR;
        let op = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
        let families = vec![
            (decode, op, 0),
            (decode, op, 2),
            (vk::QueueFlags::GRAPHICS, op, 1),
        ];
        assert_eq!(
            pick_decode_family(&families, op),
            Some(1),
            "the queueCount-0 decode family is refused, the next usable one wins"
        );
        let only_zero = vec![(decode, op, 0)];
        assert_eq!(pick_decode_family(&only_zero, op), None);
        assert_eq!(
            pick_decode_family(&families, vk::VideoCodecOperationFlagsKHR::DECODE_H265),
            None,
            "a family without the operation never wins"
        );
    }

    #[test]
    fn format_feature_gates_and_storage_follow_the_features() {
        let dpb = vk::FormatFeatureFlags::VIDEO_DECODE_DPB_KHR;
        let dst = vk::FormatFeatureFlags::VIDEO_DECODE_OUTPUT_KHR;
        assert!(!dpb_format_features_ok(dpb), "DPB-only features refuse");
        assert!(!dpb_format_features_ok(dst), "OUTPUT-only features refuse");
        assert!(dpb_format_features_ok(dpb | dst));
        assert!(output_format_features_ok(dst));
        assert!(!output_format_features_ok(dpb));
        let base = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR | vk::ImageUsageFlags::SAMPLED;
        assert!(
            output_usage_with_storage(base, vk::FormatFeatureFlags::STORAGE_IMAGE)
                == base | vk::ImageUsageFlags::STORAGE,
            "STORAGE joins the output usage when the features allow it"
        );
        assert!(
            output_usage_with_storage(base, dst) == base,
            "no STORAGE feature, no STORAGE usage"
        );
    }

    #[test]
    fn format_probe_queries_split_dpb_dst_and_coincide_usages() {
        let dpb = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR;
        let dst = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
        assert!(
            dpb_format_query_usage() == dpb,
            "the DPB role is probed with VIDEO_DECODE_DPB alone (FFmpeg's \
             dedicated-DPB query), never with a combined DPB|DST mask that \
             AMD refuses with ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR"
        );
        assert!(
            !dpb_format_query_usage().contains(dst),
            "no DST bit rides on the DPB usage query"
        );
        assert!(
            output_format_query_usage()
                == dst | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED,
            "the output role is queried separately for VIDEO_DECODE_DST"
        );
        assert!(
            !output_format_query_usage().contains(dpb),
            "no DPB bit rides on the output usage query"
        );
        assert!(
            !output_format_query_usage().contains(vk::ImageUsageFlags::STORAGE),
            "STORAGE is gated on the format-features query, never probed here"
        );
        assert!(
            coincide_format_query_usage() == dpb_format_query_usage() | output_format_query_usage(),
            "only the coincident role combines DPB and DST usages (FFmpeg's \
             non-dedicated query)"
        );
        assert!(
            format_query_usage_not_supported(&VkDecodeError::Vulkan(
                vk::Result::ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR
            )),
            "a usage-refused query degrades to no format for that role"
        );
        assert!(
            !format_query_usage_not_supported(&VkDecodeError::Vulkan(
                vk::Result::ERROR_OUT_OF_HOST_MEMORY
            )),
            "every other Vulkan error still surfaces verbatim"
        );
        assert!(
            !format_query_usage_not_supported(&VkDecodeError::Unsupported("nope".into())),
            "typed unsupported outcomes are not query refusals"
        );
    }

    #[test]
    fn bitstream_capacity_aligns_up_to_the_size_alignment() {
        assert_eq!(align_up_usize(100, 64), Some(128));
        assert_eq!(align_up_usize(128, 64), Some(128));
        assert_eq!(align_up_usize(0, 4096), Some(0));
        assert_eq!(align_up_usize(100, 0), Some(100), "alignment 0 reads as 1");
        assert_eq!(align_up_usize(usize::MAX, 64), None, "overflow refuses");
    }

    #[test]
    fn a_profiles_depths_pick_the_two_plane_format_of_that_depth() {
        let profile = |luma, chroma, subsampling| {
            vk::VideoProfileInfoKHR::default()
                .chroma_subsampling(subsampling)
                .luma_bit_depth(luma)
                .chroma_bit_depth(chroma)
        };
        let (d8, d10) = (
            vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
        );
        let c420 = vk::VideoChromaSubsamplingFlagsKHR::TYPE_420;
        let c444 = vk::VideoChromaSubsamplingFlagsKHR::TYPE_444;
        assert!(
            preferred_format_for_profile(&profile(d8, d8, c420)) == Some(PREFERRED_FORMAT),
            "8-bit 4:2:0 profile -> 8-bit two-plane 4:2:0"
        );
        assert!(
            preferred_format_for_profile(&profile(d10, d10, c420)) == Some(PREFERRED_FORMAT_10BIT),
            "10-bit 4:2:0 profile -> 10-bit two-plane 4:2:0"
        );
        // 4:4:4 profiles pick the 4:4:4 two-plane pair, never a 4:2:0 substitute.
        assert!(
            preferred_format_for_profile(&profile(d8, d8, c444)) == Some(PREFERRED_FORMAT_444),
            "8-bit 4:4:4 profile -> 8-bit two-plane 4:4:4"
        );
        assert!(
            preferred_format_for_profile(&profile(d10, d10, c444))
                == Some(PREFERRED_FORMAT_444_10BIT),
            "10-bit 4:4:4 profile -> 10-bit two-plane 4:4:4"
        );
        // 4:2:2 (and absent chroma) has no presenter-visible format here.
        let c422 = vk::VideoChromaSubsamplingFlagsKHR::TYPE_422;
        let empty_chroma = vk::VideoChromaSubsamplingFlagsKHR::empty();
        for subsampling in [c422, empty_chroma] {
            for depth in [d8, d10] {
                assert!(
                    preferred_format_for_profile(&profile(depth, depth, subsampling)).is_none(),
                    "chroma 0x{:x} picks no format",
                    subsampling.as_raw()
                );
            }
        }
        assert!(ten_bit_two_plane_format(PREFERRED_FORMAT_10BIT));
        assert!(ten_bit_two_plane_format(PREFERRED_FORMAT_444_10BIT));
        assert!(!ten_bit_two_plane_format(PREFERRED_FORMAT));
        assert!(!ten_bit_two_plane_format(PREFERRED_FORMAT_444));
        assert_eq!(plane0_bytes_per_sample(PREFERRED_FORMAT), 1);
        assert_eq!(plane0_bytes_per_sample(PREFERRED_FORMAT_10BIT), 2);
        assert_eq!(plane0_bytes_per_sample(PREFERRED_FORMAT_444), 1);
        assert_eq!(plane0_bytes_per_sample(PREFERRED_FORMAT_444_10BIT), 2);
        assert!(plane0_staging_format(PREFERRED_FORMAT) == vk::Format::R8_UNORM);
        assert!(plane0_staging_format(PREFERRED_FORMAT_10BIT) == vk::Format::R16_UNORM);
        assert!(plane0_staging_format(PREFERRED_FORMAT_444) == vk::Format::R8_UNORM);
        assert!(plane0_staging_format(PREFERRED_FORMAT_444_10BIT) == vk::Format::R16_UNORM);
        // Mixed or absent depths have no presenter-visible format.
        let empty = vk::VideoComponentBitDepthFlagsKHR::empty();
        for (luma, chroma) in [(d8, d10), (d10, d8), (empty, empty), (d10, empty)] {
            assert!(
                preferred_format_for_profile(&profile(luma, chroma, c420)).is_none(),
                "mixed or absent depths pick no format"
            );
        }
    }

    #[test]
    fn the_output_pick_requires_the_preferred_format_with_the_usage() {
        let props = |format, usage| vk::VideoFormatPropertiesKHR {
            format,
            image_usage_flags: usage,
            // The probe pick also requires the 2D optimal-tiling picture shape.
            image_type: vk::ImageType::TYPE_2D,
            image_tiling: vk::ImageTiling::OPTIMAL,
            ..Default::default()
        };
        let sampled = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED;
        let dst_only = sampled & !vk::ImageUsageFlags::SAMPLED;
        let formats = vec![
            props(PREFERRED_FORMAT, sampled),
            props(PREFERRED_FORMAT_10BIT, dst_only),
            props(PREFERRED_FORMAT_10BIT, sampled),
        ];
        assert!(
            pick_preferred_format(&formats, sampled, PREFERRED_FORMAT_10BIT).map(|p| p.format)
                == Some(PREFERRED_FORMAT_10BIT),
            "the 10-bit format carrying the sampled usage, not the dst-only one"
        );
        assert!(
            pick_preferred_format(&formats, sampled, PREFERRED_FORMAT).map(|p| p.format)
                == Some(PREFERRED_FORMAT)
        );
        // A caps list without the preferred format (usage-carrying or not) refuses.
        let lacking = vec![props(PREFERRED_FORMAT, sampled)];
        assert!(
            pick_preferred_format(&lacking, sampled, PREFERRED_FORMAT_10BIT).is_none(),
            "no 10-bit two-plane format offered -> unsupported, never a substitute"
        );
        assert!(
            pick_preferred_format(&formats[..2], sampled, PREFERRED_FORMAT_10BIT).is_none(),
            "preferred format without the required usage does not count"
        );
    }

    #[test]
    fn open_params_accept_equal_8_and_10_bit_depths_only() {
        let (_au, info) = first_picture();
        let at_depth = |luma: u8, chroma: u8| {
            let mut params = info.params.clone();
            params.bit_depth_luma = luma;
            params.bit_depth_chroma = chroma;
            open_params(&params)
        };
        assert!(at_depth(8, 8).is_ok(), "8-bit opens");
        assert!(at_depth(10, 10).is_ok(), "10-bit opens at the same depths");
        for (luma, chroma) in [(10, 8), (8, 10), (12, 12), (0, 0)] {
            assert!(
                matches!(at_depth(luma, chroma), Err(VkDecodeError::BadParams(_))),
                "{luma}/{chroma}-bit refuses"
            );
        }
        let mut not420 = info.params.clone();
        not420.chroma_format_idc = 3;
        not420.bit_depth_luma = 10;
        not420.bit_depth_chroma = 10;
        assert!(
            matches!(open_params(&not420), Err(VkDecodeError::BadParams(_))),
            "10-bit non-4:2:0 refuses"
        );
    }

    #[test]
    fn session_open_guard_disarm_transfers_without_teardown() {
        use ash::vk::Handle as _;
        // Inert handles: every entry point is the loader's panic stub, so any
        // Vulkan call from the guard's drop fails this test loudly.
        let device = unsafe { ash::Device::load_with(|_| ptr::null(), vk::Device::from_raw(0x1)) };
        let instance =
            unsafe { ash::Instance::load_with(|_| ptr::null(), vk::Instance::from_raw(0x1)) };
        let video_queue = ash::khr::video_queue::DeviceFn::load(|_| ptr::null());
        let mut guard = SessionOpenGuard::new(
            &device,
            &video_queue,
            &instance,
            None,
            false,
            vk::VideoSessionKHR::null(),
            vk::VideoSessionParametersKHR::null(),
            Vec::new(),
        );
        guard.record_semaphore(vk::Semaphore::from_raw(0x1234));
        let parts = guard.disarm();
        assert_eq!(
            parts.semaphore,
            vk::Semaphore::from_raw(0x1234),
            "disarm hands the recorded handle to the caller"
        );
        // Disarmed: dropping the guard must not call into the (stub) device —
        // the Session under construction owns teardown from here.
        drop(guard);
    }

    #[test]
    fn only_an_owned_session_destroys_its_instance_and_device() {
        assert!(DeviceOwnership::Owned.destroys_instance_device());
        assert!(
            !DeviceOwnership::Shared.destroys_instance_device(),
            "a shared session must leave the lender's instance and device alive"
        );
    }

    /// An inert device guard for host tests: null entry points and shared ownership,
    /// so dropping it (and the null-handle slots/semaphores built on it) never calls
    /// into a driver. The handle still stamps leases like a real device's would.
    fn inert_device_guard(raw: u64) -> Arc<DeviceGuard> {
        use ash::vk::Handle;
        Arc::new(DeviceGuard {
            entry: None,
            instance: None,
            // SAFETY: the loader returns null for every entry point; nothing on this
            // guard is ever called (destroys is false and its handles are null).
            device: unsafe { ash::Device::load_with(|_| ptr::null(), vk::Device::from_raw(raw)) },
            ownership: DeviceOwnership::Shared,
            validation: None,
        })
    }

    /// A null-handle output slot on `guard`'s (inert) device, for pool/lease tests.
    fn dummy_output_slot(guard: &Arc<DeviceGuard>) -> Arc<PictureSlot> {
        Arc::new(PictureSlot {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            semaphore_guard: Some(Arc::new(SemaphoreGuard {
                semaphore: vk::Semaphore::null(),
                device_guard: Arc::clone(guard),
            })),
            device_guard: Arc::clone(guard),
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            shared_families: Arc::from([]),
        })
    }

    #[test]
    fn a_lease_stamps_its_device_and_returns_its_slot_on_drop() {
        use ash::vk::Handle;
        let guard = inert_device_guard(0x1234);
        let slot = dummy_output_slot(&guard);
        let pool = Arc::new(FreeList::new(vec![Arc::clone(&slot)]));
        let taken = pool.take().expect("one free slot");
        assert!(pool.is_empty(), "the taken slot left the pool");
        let lease = OutputLease::new(taken, 7, 2, PREFERRED_FORMAT, 3, Arc::clone(&pool));
        assert_eq!(lease.device(), vk::Device::from_raw(0x1234));
        assert_eq!(lease.semaphore(), vk::Semaphore::null());
        assert_eq!(lease.image(), vk::Image::null());
        assert_eq!(lease.semaphore_value(), 7);
        assert_eq!(lease.generation(), 3);
        drop(lease);
        assert_eq!(
            pool.len(),
            1,
            "dropping the lease returns its slot to the pool"
        );
        let back = pool.take().expect("the returned slot");
        assert!(Arc::ptr_eq(&back, &slot), "the same slot came back");
    }

    #[test]
    fn output_sharing_families_uses_concurrent_only_for_distinct_families() {
        // Single-family device: EXCLUSIVE with no family list (VUID 00942).
        let (mode, fams) = output_sharing_families(0, 0, [0]);
        assert_eq!(mode.as_raw(), vk::SharingMode::EXCLUSIVE.as_raw());
        assert!(fams.is_empty());

        // Typical discrete GPU (decode = 3, copy/graphics = 0): CONCURRENT over [3, 0].
        let (mode, fams) = output_sharing_families(3, 0, [0]);
        assert_eq!(mode.as_raw(), vk::SharingMode::CONCURRENT.as_raw());
        assert_eq!(fams, vec![3, 0]);

        // Transfer-first GPU (decode = 2, copy = 0, graphics = [1, 1, 2]): unique list [2, 0, 1].
        let (mode, fams) = output_sharing_families(2, 0, [1, 1, 2, 0]);
        assert_eq!(mode.as_raw(), vk::SharingMode::CONCURRENT.as_raw());
        assert_eq!(fams, vec![2, 0, 1]);
    }

    #[test]
    fn lease_reports_sharing_mode_and_shared_queue_families() {
        let guard = inert_device_guard(0x5678);
        let concurrent_slot = Arc::new(PictureSlot {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            semaphore_guard: Some(Arc::new(SemaphoreGuard {
                semaphore: vk::Semaphore::null(),
                device_guard: Arc::clone(&guard),
            })),
            device_guard: Arc::clone(&guard),
            sharing_mode: vk::SharingMode::CONCURRENT,
            shared_families: Arc::from([3u32, 0u32]),
        });
        let pool = Arc::new(FreeList::new(Vec::new()));
        let lease = OutputLease::new(
            concurrent_slot,
            1,
            3,
            PREFERRED_FORMAT,
            1,
            Arc::clone(&pool),
        );
        assert_eq!(
            lease.sharing_mode().as_raw(),
            vk::SharingMode::CONCURRENT.as_raw()
        );
        assert!(lease.shared_with(3));
        assert!(lease.shared_with(0));
        assert!(!lease.shared_with(1));

        let exclusive_slot = dummy_output_slot(&guard);
        let exclusive_lease = OutputLease::new(exclusive_slot, 1, 3, PREFERRED_FORMAT, 1, pool);
        assert_eq!(
            exclusive_lease.sharing_mode().as_raw(),
            vk::SharingMode::EXCLUSIVE.as_raw()
        );
        assert!(exclusive_lease.shared_with(3));
        assert!(!exclusive_lease.shared_with(0));
    }

    #[test]
    fn readback_barriers_keep_ignored_families_and_valid_queue_stages() {
        use ash::vk::Handle as _;
        let image = vk::Image::from_raw(0x99);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::PLANE_0,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        // Cross-family (CONCURRENT output image): never put VIDEO_DECODE_KHR on copy_queue.
        let pre_cross = readback_pre_copy_barrier(image, range, false);
        assert_eq!(pre_cross.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(pre_cross.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(
            pre_cross.src_stage_mask.as_raw(),
            vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()
        );
        assert_eq!(
            pre_cross.src_access_mask.as_raw(),
            vk::AccessFlags2::NONE.as_raw()
        );
        assert!(
            !pre_cross
                .src_stage_mask
                .contains(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
        );
        assert!(
            !pre_cross
                .src_access_mask
                .contains(vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
        );
        assert_eq!(
            pre_cross.dst_stage_mask.as_raw(),
            vk::PipelineStageFlags2::COPY.as_raw()
        );
        assert_eq!(
            pre_cross.dst_access_mask.as_raw(),
            vk::AccessFlags2::TRANSFER_READ.as_raw()
        );
        assert_eq!(
            pre_cross.old_layout.as_raw(),
            vk::ImageLayout::VIDEO_DECODE_DST_KHR.as_raw()
        );
        assert_eq!(
            pre_cross.new_layout.as_raw(),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL.as_raw()
        );

        let post_cross = readback_post_copy_barrier(image, range, false);
        assert_eq!(post_cross.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(post_cross.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(
            post_cross.src_stage_mask.as_raw(),
            vk::PipelineStageFlags2::COPY.as_raw()
        );
        assert_eq!(
            post_cross.src_access_mask.as_raw(),
            vk::AccessFlags2::TRANSFER_READ.as_raw()
        );
        assert_eq!(
            post_cross.dst_stage_mask.as_raw(),
            vk::PipelineStageFlags2::NONE.as_raw()
        );
        assert_eq!(
            post_cross.dst_access_mask.as_raw(),
            vk::AccessFlags2::NONE.as_raw()
        );
        assert_eq!(
            post_cross.old_layout.as_raw(),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL.as_raw()
        );
        assert_eq!(
            post_cross.new_layout.as_raw(),
            vk::ImageLayout::VIDEO_DECODE_DST_KHR.as_raw()
        );

        // Same-family (EXCLUSIVE output image): decode stage valid on the shared queue.
        let pre_same = readback_pre_copy_barrier(image, range, true);
        assert_eq!(pre_same.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(pre_same.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(
            pre_same.src_stage_mask.as_raw(),
            vk::PipelineStageFlags2::VIDEO_DECODE_KHR.as_raw()
        );
        assert_eq!(
            pre_same.src_access_mask.as_raw(),
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR.as_raw()
        );
        let post_same = readback_post_copy_barrier(image, range, true);
        assert_eq!(post_same.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(post_same.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(
            post_same.dst_stage_mask.as_raw(),
            vk::PipelineStageFlags2::VIDEO_DECODE_KHR.as_raw()
        );
        assert_eq!(
            post_same.dst_access_mask.as_raw(),
            vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR.as_raw()
        );
    }

    #[test]
    fn std_params_mirror_the_clip_sps_pps() {
        let (_au, info) = first_picture();
        let params = &info.params;
        let owned = OwnedStdParams::build(params).unwrap();
        eprintln!(
            "vk_decode clip params: profile={} level={} coded={}x{} max_ref={} \
             seq_scaling={} pic_scaling={} vui={:?}",
            params.profile_idc,
            params.level_idc,
            params.coded_width,
            params.coded_height,
            params.max_num_ref_frames,
            params
                .h264
                .as_ref()
                .unwrap()
                .seq_scaling_matrix_present_flag,
            params
                .h264
                .as_ref()
                .unwrap()
                .pic_scaling_matrix_present_flag,
            params.h264.as_ref().unwrap().vui.is_some(),
        );
        assert_eq!(owned.sps.profile_idc, 100, "High profile");
        assert_eq!(
            owned.sps.level_idc,
            std_level_idc(params.level_idc).unwrap()
        );
        assert_eq!(owned.sps.pic_width_in_mbs_minus1, 119);
        assert_eq!(
            owned.sps.max_num_ref_frames as u32,
            params.max_num_ref_frames
        );
        assert_eq!(
            owned.pps.pic_parameter_set_id,
            params.h264.as_ref().unwrap().pps_id
        );
        // The clip's scaling story decides the pointer contract: lists handed over only
        // when the bitstream carries them, null pointers (driver defaults) otherwise.
        let h264 = params.h264.as_ref().unwrap();
        assert_eq!(
            owned.sps.pScalingLists.is_null(),
            !h264.seq_scaling_matrix_present_flag
        );
        assert_eq!(
            owned.pps.pScalingLists.is_null(),
            !h264.pic_scaling_matrix_present_flag,
            "the PPS lists gate on the pic flag only"
        );
        if let Some(lists) = owned.pps_lists.as_ref() {
            assert_eq!(lists.scaling_list_present_mask, 0x0FFF);
        }
    }

    #[test]
    fn slice_packing_rebuilds_annex_b_at_phase1_ranges() {
        let (au, info) = first_picture();
        let mut packed = Vec::new();
        let offsets = pack_slice_ranges(&au, &info, &mut packed).unwrap();
        assert_eq!(offsets.len(), info.slices.len());
        assert!(!offsets.is_empty());
        assert_eq!(offsets[0], 0);
        for (slice, offset) in info.slices.iter().zip(&offsets) {
            let at = *offset as usize;
            assert_eq!(&packed[at..at + 4], &[0, 0, 0, 1], "start code per slice");
            // The first slice's NAL header follows its start code (IDR: 0x65).
            let header = packed[at + 4];
            assert_eq!(header & 0x1F, 5, "IDR slice NAL type 5");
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

    /// The Phase 2 gate: decode the clip's first 30 access units natively and compare the
    /// luma hash of the first complete pictures against the software FFmpeg path
    /// (`media::VideoDecoder` with no hardware, whose `FrameInfo` exposes plane 0 rows).
    /// A device without video decode reports its caps and returns — that is a probe result,
    /// not a pass: run it where the caps promise decode and require the hashes to match.
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h264; run with --ignored --nocapture"]
    fn vk_decode_h264_clip_luma_matches_ffmpeg() {
        use sha2::{Digest, Sha256};
        let clip = crate::mp4::read(H264_CLIP).expect("bundled H.264 clip");
        let mut parser = Parser::new();
        let first = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        eprintln!(
            "vk_decode gate: profile={} level={} coded={}x{} display={}x{} max_ref={}",
            params.profile_idc,
            params.level_idc,
            params.coded_width,
            params.coded_height,
            params.display_width,
            params.display_height,
            params.max_num_ref_frames
        );
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("vk_decode gate: UNSUPPORTED here: {error}");
                return;
            }
        };
        eprintln!(
            "vk_decode gate: mode={} dpb_format={} output_format={}",
            session.mode(),
            session.format.as_raw(),
            session.output_format.as_raw()
        );
        const HASHED: usize = 5;
        let mut vk_hashes: Vec<String> = Vec::new();
        let mut parser = Parser::new();
        for (index, au) in clip.samples.iter().take(30).enumerate() {
            let info = parser
                .parse_access_unit(Codec::H264, au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            // Flushed progress trail: if the host dies inside the submit below,
            // a redirected log still names the AU that was in flight.
            eprintln!("vk_decode gate AU {index}: submitting");
            {
                use std::io::Write as _;
                let _ = std::io::stderr().flush();
            }
            let decoded = session
                .decode_picture(au, &info)
                .unwrap_or_else(|e| panic!("native decode AU {index}: {e}"));
            if vk_hashes.len() < HASHED {
                let plane = session
                    .copy_plane0_to_host(decoded.output_image)
                    .unwrap_or_else(|e| panic!("plane copy AU {index}: {e}"));
                assert_eq!(
                    plane.len(),
                    (params.display_width * params.display_height) as usize
                        * plane0_bytes_per_sample(session.output_format),
                    "tight display luma rows (2 bytes/sample at 10-bit)"
                );
                vk_hashes.push(format!("{:x}", Sha256::digest(&plane)));
            }
        }
        assert_eq!(
            vk_hashes.len(),
            HASHED,
            "first pictures hashed: {vk_hashes:?}"
        );
        match ffmpeg_luma_hashes(
            &clip.samples,
            HASHED,
            params.display_width,
            params.display_height,
        ) {
            Some(ffmpeg_hashes) => {
                eprintln!("vk_decode gate: native hashes  {vk_hashes:?}");
                eprintln!("vk_decode gate: ffmpeg hashes  {ffmpeg_hashes:?}");
                assert_eq!(vk_hashes, ffmpeg_hashes, "luma must match FFmpeg exactly");
            }
            None => {
                eprintln!(
                    "vk_decode gate: no FFmpeg luma reference available here; \
                     native hashes (stability across runs not compared): {vk_hashes:?}"
                );
            }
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
    /// halves of the now-asynchronous submit: `submit_us` is the interval
    /// `Instant` immediately before `Session::decode_picture` to immediately
    /// after it returns (parameter check, slice packing/staging copy, command
    /// recording, the video-decode submit — no fence wait, unlike before the
    /// async ring), and `ready_us` extends that same start to an explicit
    /// bench-only `wait_timeline` on the lease's value, i.e. submit start to
    /// GPU completion under pipeline load (the one place a bench may wait).
    /// `throughput_au_s` is the timed AUs over the wall clock of the five
    /// timed passes (parses included). Both intervals exclude the lease drop
    /// (taken before it, which only then recycles the output slot as in the
    /// gate). A fresh parser per pass replays the gate's parse sequence
    /// identically; the first AU's IDR clears the session DPB. NEVER RUN HERE:
    /// this host is banned from Vulkan decode execution (see the module header).
    #[test]
    #[ignore = "needs a GPU with VK_KHR_video_decode_queue + VK_KHR_video_decode_h264; \
                run with --ignored --nocapture on a suitable host (never the banned one)"]
    fn gpu_bench_h264_vk_decode_latency() {
        use std::time::Instant;
        let clip = crate::mp4::read(H264_CLIP).expect("bundled H.264 clip");
        let mut parser = Parser::new();
        let first = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .expect("first AU parses");
        let params = first.params.clone();
        let mut session = match Session::open(&params, 8 << 20) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("BENCH gpu_bench_h264_vk_decode_latency unsupported: {error}");
                return;
            }
        };
        // Warmup: one full untimed pass (fresh parser, like each timed pass).
        {
            let mut parser = Parser::new();
            for (index, au) in clip.samples.iter().enumerate() {
                let info = parser
                    .parse_access_unit(Codec::H264, au)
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
            let mut parser = Parser::new();
            for (index, au) in clip.samples.iter().enumerate() {
                let info = parser
                    .parse_access_unit(Codec::H264, au)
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
            "BENCH gpu_bench_h264_vk_decode_latency codec=h264 api=vk au_per_pass={} \
             passes=5 au_timed={} median_ms={:.3} p95_ms={:.3} mean_ms={:.3} \
             median_no_first_ms={:.3} ready_median_ms={:.3} ready_p95_ms={:.3} \
             ready_mean_ms={:.3} throughput_au_s={throughput:.1}",
            clip.samples.len(),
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

    #[test]
    fn free_list_takes_returns_and_exhausts() {
        let list = FreeList::new(vec![1, 2, 3]);
        assert_eq!(list.len(), 3);
        assert_eq!(list.take(), Some(3), "LIFO pop");
        assert_eq!(list.take(), Some(2));
        list.give_back(9);
        assert_eq!(list.take(), Some(9), "a returned slot is taken again first");
        assert_eq!(list.take(), Some(1));
        assert_eq!(list.take(), None, "exhausted: the PipelineFull outcome");
        assert!(list.is_empty());
        list.give_back(4);
        assert_eq!(list.len(), 1);
        list.clear();
        assert!(list.is_empty(), "clear drops every free slot");
    }

    /// A synthetic reference picture cloned from the clip's shape for the DPB
    /// eviction tests (identity and marking overridden; params are the clip's).
    fn dpb_picture(frame_num: u32, poc: i32) -> PictureInfo {
        use crate::native_decode::types::RefMarking;
        let (_au, mut info) = first_picture();
        info.frame_num = frame_num;
        info.poc = poc;
        info.poc_lsb = poc as u32;
        info.poc_msb = 0;
        info.delta_poc_bottom = 0;
        info.is_idr = false;
        info.is_reference = true;
        info.nal_ref_idc = 1;
        info.ref_marking = RefMarking {
            adaptive: false,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            ops: Vec::new(),
        };
        info
    }

    #[test]
    fn guarded_apply_picture_uses_spec_lists_and_protects_listed_refs() {
        // Full pool (3 slots); the current P picture's spec list names only
        // frame 2 (active count 1). The DPB's protected allocation evicts the
        // lowest-POC unlisted picture (frame 0) and keeps the listed frame 2.
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&dpb_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        let mut current = dpb_picture(3, 6);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        let lists = dpb.default_ref_lists_for(&current);
        assert_eq!(lists.l0.len(), 1);
        assert_eq!(lists.l0[0].frame_num, 2, "spec list names only frame 2");
        let slot = apply_picture_guarded(&mut dpb, &current).unwrap();
        assert_eq!(dpb.slot_of(3), Some(slot));
        assert_eq!(dpb.slot_of(0), None, "lowest-POC unlisted made room");
        assert!(dpb.slot_of(2).is_some(), "the listed reference survived");
    }

    #[test]
    fn guarded_apply_picture_prefers_the_transient_victim() {
        // Full pool: a high-POC transient plus two short-term references. The
        // DPB's allocation evicts the transient first regardless of POC.
        let mut dpb = Dpb::new(3, 16);
        let mut transient = dpb_picture(0, 100);
        transient.is_reference = false;
        transient.nal_ref_idc = 0;
        dpb.apply_picture(&transient).unwrap();
        dpb.apply_picture(&dpb_picture(1, 0)).unwrap();
        dpb.apply_picture(&dpb_picture(2, 2)).unwrap();
        let mut current = dpb_picture(3, 6);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        let slot = apply_picture_guarded(&mut dpb, &current).unwrap();
        assert_eq!(dpb.slot_of(3), Some(slot));
        assert_eq!(dpb.slot_of(0), None, "the transient made room");
        assert!(dpb.slot_of(1).is_some() && dpb.slot_of(2).is_some());
    }

    #[test]
    fn guarded_apply_picture_protects_mmco_targets() {
        // Full pool, no transient. The current P picture lists only frame 2;
        // adaptive MMCO ops name frame 0 (op 1, unmark) and frame 1 (op 3,
        // promote to long-term) - neither listed nor ref-list-modification
        // targets. Every slot is protected, so the guarded insert refuses
        // with ReferenceEvicted and leaves the DPB exactly as it was: no
        // MMCO target is evicted or silently promoted/unmarked away.
        use crate::native_decode::types::MmcoOp;
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&dpb_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        let mut current = dpb_picture(3, 6);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        current.num_ref_idx_l1_active = 0;
        current.ref_marking.adaptive = true;
        current.ref_marking.ops = vec![
            MmcoOp {
                operation: 1,
                difference_of_pic_nums_minus1: 2,
                long_term_pic_num: 0,
                long_term_frame_idx: 0,
                max_long_term_frame_idx_plus1: 0,
            },
            MmcoOp {
                operation: 3,
                difference_of_pic_nums_minus1: 1,
                long_term_pic_num: 0,
                long_term_frame_idx: 0,
                max_long_term_frame_idx_plus1: 0,
            },
        ];
        assert_eq!(dpb.default_ref_lists_for(&current).l0.len(), 1);
        assert!(
            matches!(
                apply_picture_guarded(&mut dpb, &current),
                Err(VkDecodeError::ReferenceEvicted)
            ),
            "no safe victim must refuse fatally"
        );
        assert_eq!(dpb.len(), 3, "the refusal mutates nothing");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(1).is_some() && dpb.slot_of(2).is_some());
        assert!(
            !dpb.is_long_term_pinned(1),
            "the op-3 target was not promoted by a refused insert"
        );
    }

    #[test]
    fn guarded_apply_picture_surfaces_exhausted_as_reference_evicted() {
        // Capacity 2, full, and the current P picture lists both occupants:
        // every slot is protected, so the DPB returns Exhausted without
        // mutation and the guard surfaces it as the fatal ReferenceEvicted.
        let mut dpb = Dpb::new(2, 16);
        dpb.apply_picture(&dpb_picture(0, 0)).unwrap();
        dpb.apply_picture(&dpb_picture(1, 2)).unwrap();
        let mut current = dpb_picture(2, 4);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 2;
        assert_eq!(dpb.default_ref_lists_for(&current).l0.len(), 2);
        assert!(
            matches!(
                apply_picture_guarded(&mut dpb, &current),
                Err(VkDecodeError::ReferenceEvicted)
            ),
            "Exhausted must surface as ReferenceEvicted"
        );
        assert_eq!(dpb.len(), 2, "Exhausted mutates nothing");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(1).is_some());
    }

    #[test]
    fn spec_b_lists_are_still_submitted_after_guarded_insert() {
        // Six references (short-term past 0/1/2, future 4/5, long-term 3) and a
        // free slot for the current B picture (POC 8): the spec B lists the
        // session submits keep their order, and the guarded insert succeeds.
        let mut dpb = Dpb::new(7, 16);
        for (frame_num, poc) in [(0, 0), (1, 2), (2, 4), (3, 6), (4, 10), (5, 12)] {
            dpb.apply_picture(&dpb_picture(frame_num, poc)).unwrap();
        }
        assert!(dpb.mark_long_term(3, 0));
        let mut current = dpb_picture(6, 8);
        current.slice_type = SliceKind::B;
        current.num_ref_idx_l0_active = 6;
        current.num_ref_idx_l1_active = 6;
        let lists = dpb.default_ref_lists_for(&current);
        assert_eq!(
            lists.l0.iter().map(|r| r.frame_num).collect::<Vec<_>>(),
            vec![2, 1, 0, 4, 5, 3],
            "spec B list 0"
        );
        assert_eq!(
            lists.l1.iter().map(|r| r.frame_num).collect::<Vec<_>>(),
            vec![4, 5, 2, 1, 0, 3],
            "spec B list 1"
        );
        let slot = apply_picture_guarded(&mut dpb, &current).unwrap();
        assert_eq!(dpb.slot_of(6), Some(slot));
    }

    #[test]
    fn idr_pictures_get_empty_reference_lists() {
        let mut dpb = Dpb::new(4, 16);
        dpb.apply_picture(&dpb_picture(0, 0)).unwrap();
        let mut current = dpb_picture(1, 2);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        current.num_ref_idx_l1_active = 0;
        let non_idr = active_h264_references(&dpb, &current);
        assert_eq!(non_idr.len(), 1, "a normal picture lists the occupant");
        current.is_idr = true;
        let idr = active_h264_references(&dpb, &current);
        assert!(
            idr.is_empty(),
            "an IDR decodes against the cleared DPB, never stale references"
        );
    }

    #[test]
    fn active_references_keep_all_dpb_slots_even_when_active_count_is_1() {
        // Low-latency RFI/LTR stream: SPS allows 4 refs, DPB holds 3 frames
        // (including an LTR at frame 0), current P-slice sets num_ref_idx_l0_active = 1.
        // Vulkan `pReferenceSlots` must bind all 3 DPB slots, never truncate to 1.
        let mut dpb = Dpb::with_decode_slot(4, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&dpb_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        assert!(dpb.mark_long_term(0, 2));
        let mut current = dpb_picture(3, 6);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        let refs = active_h264_references(&dpb, &current);
        assert_eq!(refs.len(), 3, "every live DPB ref must be bound");
        let ref_infos: Vec<_> = refs
            .iter()
            .map(|r| build_h264_reference_info(r, 0))
            .collect();
        let ltr = ref_infos
            .iter()
            .find(|info| info.flags.used_for_long_term_reference() == 1)
            .expect("LTR slot included");
        assert_eq!(
            ltr.FrameNum, 2,
            "LTR ReferenceInfo::FrameNum must be long_term_frame_idx (2), not frame_num (0)"
        );
        let st = ref_infos
            .iter()
            .find(|info| info.PicOrderCnt[0] == 4)
            .expect("short-term slot included");
        assert_eq!(st.flags.used_for_long_term_reference(), 0);
        assert_eq!(st.FrameNum, 2);
    }

    #[test]
    fn setup_reference_uses_allocated_slot_and_long_term_frame_idx() {
        use crate::native_decode::types::MmcoOp;
        let mut dpb = Dpb::with_decode_slot(16, 16);
        assert_eq!(
            dpb.capacity(),
            17,
            "with_decode_slot(16) reserves 16 ref slots + 1 decode target"
        );
        // IDR with long_term_reference_flag: FrameNum must be long_term_frame_idx (0).
        let mut idr_lt = dpb_picture(7, 0);
        idr_lt.is_idr = true;
        idr_lt.ref_marking.long_term_reference_flag = true;
        let idr_slot = dpb.apply_picture(&idr_lt).unwrap();
        let idr_setup = build_h264_setup_reference_info(&dpb, idr_slot, &idr_lt);
        assert_eq!(idr_setup.flags.used_for_long_term_reference(), 1);
        assert_eq!(idr_setup.FrameNum, 0);

        // Non-reference picture sharing frame_num=7 with the LTR slot must NOT inherit LTR.
        let mut non_ref = dpb_picture(7, 2);
        non_ref.is_reference = false;
        non_ref.nal_ref_idc = 0;
        let non_ref_slot = dpb.apply_picture(&non_ref).unwrap();
        let non_ref_setup = build_h264_setup_reference_info(&dpb, non_ref_slot, &non_ref);
        assert_eq!(non_ref_setup.flags.used_for_long_term_reference(), 0);
        assert_eq!(non_ref_setup.FrameNum, 7);

        // MMCO op 5 + op 4 + op 6 (long_term_frame_idx = 3) resets slot.frame_num = 0
        // while info.frame_num = 9: slot-based lookup still detects LT3 and sets FrameNum = 3.
        let mut op5_op6 = dpb_picture(9, 10);
        op5_op6.ref_marking.adaptive = true;
        op5_op6.ref_marking.ops = vec![
            MmcoOp {
                operation: 5,
                difference_of_pic_nums_minus1: 0,
                long_term_pic_num: 0,
                long_term_frame_idx: 0,
                max_long_term_frame_idx_plus1: 0,
            },
            MmcoOp {
                operation: 4,
                difference_of_pic_nums_minus1: 0,
                long_term_pic_num: 0,
                long_term_frame_idx: 0,
                max_long_term_frame_idx_plus1: 4,
            },
            MmcoOp {
                operation: 6,
                difference_of_pic_nums_minus1: 0,
                long_term_pic_num: 0,
                long_term_frame_idx: 3,
                max_long_term_frame_idx_plus1: 0,
            },
        ];
        let op6_slot = dpb.apply_picture(&op5_op6).unwrap();
        let op6_setup = build_h264_setup_reference_info(&dpb, op6_slot, &op5_op6);
        assert_eq!(op6_setup.flags.used_for_long_term_reference(), 1);
        assert_eq!(op6_setup.FrameNum, 3);
    }

    #[test]
    fn pps_scaling_lists_gate_on_the_pic_flag_only() {
        let (_au, info) = first_picture();
        let mut params = info.params.clone();
        let h264 = params.h264.as_mut().unwrap();
        h264.seq_scaling_matrix_present_flag = true;
        h264.pic_scaling_matrix_present_flag = false;
        let owned = OwnedStdParams::build(&params).unwrap();
        assert!(owned.sps_lists.is_some(), "SPS lists follow the SPS flag");
        assert!(
            owned.pps_lists.is_none(),
            "PPS lists stay null while the pic flag is clear, even with SPS lists"
        );
        params
            .h264
            .as_mut()
            .unwrap()
            .pic_scaling_matrix_present_flag = true;
        let owned = OwnedStdParams::build(&params).unwrap();
        assert!(
            owned.pps_lists.is_some(),
            "pic flag set hands the PPS lists over"
        );
    }

    #[test]
    fn opened_params_comparison_catches_same_id_content_changes() {
        let (_au, info) = first_picture();
        assert!(same_opened_params(&info.params, &info.params));
        let mut coded = info.params.clone();
        coded.coded_width += 16;
        assert!(
            !same_opened_params(&info.params, &coded),
            "dimensions differ"
        );
        let mut cropped = info.params.clone();
        cropped.h264.as_mut().unwrap().frame_crop_right_offset += 1;
        assert!(
            !same_opened_params(&info.params, &cropped),
            "cropping differs"
        );
        let mut scaled = info.params.clone();
        scaled.h264.as_mut().unwrap().scaling_lists_4x4[0][0] ^= 1;
        assert!(
            !same_opened_params(&info.params, &scaled),
            "scaling lists differ"
        );
        let mut refs = info.params.clone();
        refs.max_num_ref_frames += 1;
        assert!(!same_opened_params(&info.params, &refs), "max refs differ");
        let mut depth = info.params.clone();
        depth.bit_depth_luma += 2;
        depth.bit_depth_chroma += 2;
        assert!(!same_opened_params(&info.params, &depth), "depths differ");
    }

    #[test]
    fn session_generations_increase_monotonically() {
        let first = next_session_generation();
        let second = next_session_generation();
        assert!(first >= 1 && second == first + 1, "{first} then {second}");
    }

    /// Luma hashes (SHA-256 over tight display rows) of the first `count` software-decoded
    /// pictures, or `None` when the software decoder cannot run in this environment. The
    /// bundled clip is 8-bit, so the hash compare this feeds is exercised 8-bit only; for
    /// a 10-bit software frame the rows below are still read tight at 2 bytes/sample (the
    /// frame's stored plane-0 layout), but equality with the Vulkan `R16` copy is not
    /// claimed — the `G10X6` to `R16` UNORM conversion may differ in the low bits.
    fn ffmpeg_luma_hashes(
        samples: &[Vec<u8>],
        count: usize,
        display_width: u32,
        display_height: u32,
    ) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let mut decoder = crate::media::VideoDecoder::open(
            crate::media::Codec::H264,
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

    #[test]
    fn mapped_slice_packs_annex_b_with_tail_padding_and_overflow_guard() {
        let (au, info) = first_picture();
        let mut expected = Vec::new();
        let expected_offsets = pack_slice_ranges(&au, &info, &mut expected).unwrap();
        let packed_len = annex_b_slices_len(&au, info.slices.iter().map(|s| &s.nal_range))
            .expect("annex_b_slices_len succeeds");
        assert_eq!(packed_len, expected.len());

        let Ok(padded) = padded_bitstream_size(packed_len, 256, packed_len + 512).unwrap() else {
            panic!("expected padded size within capacity");
        };
        assert_eq!(padded % 256, 0);
        assert!(padded >= packed_len);

        let mut staging = vec![0xAAu8; padded + 16];
        let offsets = {
            // SAFETY: `staging` owns writable memory of length `padded + 16`.
            let mut mapped = unsafe { MappedSlice::new(staging.as_mut_ptr(), padded) };
            let offsets = pack_slice_ranges(&au, &info, &mut mapped).unwrap();
            assert_eq!(mapped.byte_len(), expected.len());
            mapped.zero_pad(padded);
            offsets
        };
        assert_eq!(offsets, expected_offsets);
        assert_eq!(&staging[..expected.len()], &expected[..]);
        assert!(staging[expected.len()..padded].iter().all(|&b| b == 0));
        assert!(staging[padded..].iter().all(|&b| b == 0xAA));

        // Too-small capacity reports overflow without mutating tail or panicking.
        let mut tiny = [0x55u8; 4];
        // SAFETY: `tiny` owns 4 writable bytes.
        let mut tiny_mapped = unsafe { MappedSlice::new(tiny.as_mut_ptr(), tiny.len()) };
        assert!(matches!(
            pack_slice_ranges(&au, &info, &mut tiny_mapped),
            Err(VkDecodeError::Overflow)
        ));
        assert!(matches!(
            padded_bitstream_size(packed_len, 256, packed_len - 1),
            Some(Err(_))
        ));
    }
}
