//! Phase 3 of the native FFmpeg-free desktop decoders (`docs/designs/30-native-desktop-decoders.md`):
//! a native Windows D3D12 Video Decode (`ID3D12VideoDecodeCommandList::DecodeFrame`) H.264 session
//! fed by Phase 1's parser/DPB, mirroring `vk_decode`'s shape. Compile-checked only in this wave:
//! the `#[ignore]`d GPU test at the bottom must NOT be run on this host (its AMD Windows driver
//! crashes on new decode paths; D3D11VA via FFmpeg stays the only proven-safe path here).
//!
//! Windows-crate audit (windows 0.62.2, the version pinned in `Cargo.toml`): the D3D12 video
//! interfaces and `D3D12_VIDEO_DECODE_*` structs live in `windows::Win32::Media::MediaFoundation`
//! (gated on `Win32_Graphics_Direct3D12`, some fields also on `Win32_Graphics_Dxgi_Common`), not in
//! `Win32_Graphics_Direct3D12` — hence the two features added to `Cargo.toml` next to the already
//! enabled `Win32_Graphics_Dxgi_Common`. The crate carries *no* `DXVA_PicParams_H264` /
//! `DXVA_PicParams_HEVC` types at all (verified by grepping the vendored 0.62.2 sources), so the
//! packed DXVA mirrors below are defined locally from the SDK `dxva.h` layout
//! (`#[repr(C, packed(1))]`, matching its `#pragma pack(1)`). HEVC pic-params are therefore also
//! absent as crate types; this wave is H.264-only (HEVC `HevcPictureInfo` + a HEVC DPB slot mapping
//! are future work, and the HEVC-Vulkan worker owns that surface today).
//!
//! Presenter bridge: the D3D11 presenter path consumes
//! `media::Frame::from_shared(d3d11::SharedFrame, …)`, and `SharedFrame` is D3D11VA-specific — it
//! leases a slot of the FFmpeg `DecodeBridge` (decode/render D3D11 device pair, `AVFrame` export,
//! bridge fences). A D3D12 decoded resource is therefore not wrapped in it: pool resources here
//! are created `D3D12_HEAP_FLAG_SHARED`, and the wired pipeline rung
//! (`stream::pipeline::d3d12_direct`) hands the presenter an [`OutputLease`] behind
//! `media::Picture::D3d12Video`; the presenter waits the lease's fence ([`OutputLease::wait`]),
//! opens [`OutputLease::shared_handle`] as an `ID3D11Texture2D` on the presenter device (same
//! adapter) and copies slice 0 into its video texture, feeding the same copied-D3D11VA
//! downstream (the held-direct branch stays `SharedFrame`/`media::Frame`-only). Every
//! picture — reference or not — decodes into its DPB slot and is then copied into a
//! distinct leased transient output (see [`OutputLease`]), so DPB eviction can never
//! overwrite a picture the presenter still shows: the copy runs only after the decode
//! fence completes, and the slot is reusable the moment that copy has been submitted.
//! The copy cannot ride the video-decode command list (the windows crate's
//! `ID3D12VideoDecodeCommandList` vtable offers `DecodeFrame`/`ResourceBarrier` but no
//! texture copy), so it runs on a separate direct list after a bounded CPU fence wait
//! for the decode — the staging-reuse wait below already serializes submits on fence
//! completion, so this adds no queue-jump a Vulkan-style session does not also pay.
//! The presenter's D3D11 copy out of the transient is ordered the same way in the
//! other direction: the presenter opens this session's shared fences as
//! `ID3D11Fence`s (`ID3D11Device5::OpenSharedFence`), waits the decode fence on its
//! context (`ID3D11DeviceContext4::Wait`) before copying, and signals a per-transient
//! shared fence (`Context4::Signal`) after the copy; the session waits that fence
//! (bounded) before reusing the transient, so the D3D12 copy-in can never overwrite
//! a texture the D3D11 copy is still reading.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::dpb::{Dpb, DpbError, RefFrame, RefLists};
use super::types::{
    Codec, CodecParams, ParseError, PictureInfo, RefPicListModification, SliceKind,
};

/// Why a D3D12VA session could not be opened or a picture could not be decoded. The `Windows`
/// variant stores the formatted `windows_core::Error` text, keeping this type usable from the
/// pure (non-Windows) builder surface too.
#[derive(Debug)]
pub enum D3d12DecodeError {
    /// The adapter/device does not offer this decode configuration; the message names what is
    /// missing (capability lines are part of the message, never a silent fall-through).
    Unsupported(String),
    /// A Windows/D3D12 call failed (message is the formatted OS error).
    Windows(String),
    /// The access unit did not parse (Phase 1 parser).
    Parse(ParseError),
    /// The software DPB could not place the picture.
    Dpb(DpbError),
    /// Session parameters this phase refuses (non-H.264, non-8-bit-4:2:0, field pictures,
    /// parameter-set change).
    BadParams(&'static str),
    /// Every transient output resource is leased to a shown picture: decoding this access unit
    /// would overwrite a picture still on screen, so the caller drops it. Nothing was marked
    /// — but the dropped access unit may have been a reference picture the DPB never saw
    /// (the parser's POC has advanced past it), so the session is poisoned: subsequent
    /// non-IDR pictures are refused with [`D3d12DecodeError::Poisoned`] until an IDR
    /// clears the DPB.
    PipelineFull,
    /// The session was poisoned by a `PipelineFull` drop and this non-IDR picture would
    /// decode against a DPB missing the dropped access unit. Fatal to the session (the
    /// pipeline falls back visibly); an IDR clears the poison instead.
    Poisoned,
    /// Allocation cannot place the current picture without replacing a listed or
    /// slice-header-modification-targeted reference (no safe victim, or a target that
    /// cannot be resolved): submitting would decode against the wrong reference
    /// surface. Fatal to the session (the pipeline falls back visibly); returned
    /// before any DPB mutation or GPU submit when no safe victim exists.
    ReferenceEvicted,
    /// The fence did not reach the value within the bounded wait.
    Timeout,
    /// A size computation overflowed.
    Overflow,
}

impl fmt::Display for D3d12DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => write!(f, "unsupported: {why}"),
            Self::Windows(why) => write!(f, "windows/d3d12 call failed: {why}"),
            Self::Parse(error) => write!(f, "access unit parse failed: {error}"),
            Self::Dpb(error) => write!(f, "DPB placement failed: {error}"),
            Self::BadParams(why) => write!(f, "session parameters refused: {why}"),
            Self::PipelineFull => write!(f, "every output resource is leased to a shown picture"),
            Self::Poisoned => write!(
                f,
                "session poisoned by a dropped access unit (PipelineFull): refusing \
                 non-IDR pictures until an IDR clears the DPB"
            ),
            Self::ReferenceEvicted => write!(
                f,
                "DPB allocation would replace a listed or modification-targeted \
                 reference picture with the current picture (refusing to submit \
                 against the wrong reference)"
            ),
            Self::Timeout => write!(f, "fence wait timed out"),
            Self::Overflow => write!(f, "size computation overflowed"),
        }
    }
}

impl std::error::Error for D3d12DecodeError {}

impl From<ParseError> for D3d12DecodeError {
    fn from(error: ParseError) -> Self {
        Self::Parse(error)
    }
}

impl From<DpbError> for D3d12DecodeError {
    fn from(error: DpbError) -> Self {
        Self::Dpb(error)
    }
}

type Result<T> = std::result::Result<T, D3d12DecodeError>;

fn unsupported<T>(why: impl Into<String>) -> Result<T> {
    Err(D3d12DecodeError::Unsupported(why.into()))
}

/// One `DXVA_PicEntry_H264`: bits 0..6 the surface/slot index, bit 7 the associated flag
/// (long-term for reference entries; bottom-field for `CurrPic`, always 0 for the frame pictures
/// this phase accepts). Unused `RefFrameList` entries are the DXVA sentinel `0xFF` (index 127
/// with the associated bit set), not a bare `0x7F` — see [`build_h264_pic_params`].
pub fn h264_pic_entry(index: u32, associated: bool) -> u8 {
    ((index.min(0x7F) as u8) & 0x7F) | u8::from(associated) << 7
}

/// `DXVA_PicParams_H264` (SDK `dxva.h`, packed-1, 1040 bytes). Local mirror: the windows crate
/// does not ship this type. The `wBitFields` word holds the bitfield union (bit positions in
/// [`build_h264_pic_params`]).
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
pub struct PicParamsH264 {
    pub w_frame_width_in_mbs_minus1: u16,
    pub w_frame_height_in_mbs_minus1: u16,
    pub curr_pic: u8,
    pub num_ref_frames: u8,
    pub w_bit_fields: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub reserved16_bits: u16,
    pub status_report_feedback_number: u32,
    pub ref_frame_list: [u8; 16],
    pub curr_field_order_cnt: [i32; 2],
    pub field_order_cnt_list: [[i32; 2]; 16],
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub continuation_flag: u8,
    pub pic_init_qp_minus26: i8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub reserved8_bits_a: u8,
    pub frame_num_list: [u16; 16],
    pub used_for_reference_flags: u32,
    pub non_existing_frame_flags: u16,
    pub frame_num: u16,
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: u8,
    pub direct_8x8_inference_flag: u8,
    pub entropy_coding_mode_flag: u8,
    pub pic_order_present_flag: u8,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub redundant_pic_cnt_present_flag: u8,
    pub reserved8_bits_b: u8,
    pub slice_group_change_rate_minus1: u16,
    pub slice_group_map: [u8; 810],
}

impl Default for PicParamsH264 {
    fn default() -> Self {
        // SAFETY: all-zero is the DXVA default for every field of this packed struct.
        unsafe { std::mem::zeroed() }
    }
}

/// `DXVA_Qmatrix_H264` (224 bytes): the resolved PPS 4x4 lists and the first two resolved 8x8
/// lists — all DXVA carries. Streams whose active 8x8 list is beyond the first two cannot be
/// expressed here (documented gap; the bundled streams do not use 8x8 transforms that way).
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
pub struct QmatrixH264 {
    pub scaling_lists_4x4: [[u8; 16]; 6],
    pub scaling_lists_8x8: [[u8; 64]; 2],
}

impl Default for QmatrixH264 {
    fn default() -> Self {
        // SAFETY: all-zero scaling lists are the DXVA "no lists" encoding.
        unsafe { std::mem::zeroed() }
    }
}

/// `DXVA_Slice_H264_Short` (10 bytes): where one slice's Annex-B bytes sit in the bitstream
/// buffer. The driver parses the slice header (including any ref-list modifications) from those
/// bytes; DXVA's short form carries no per-slice header fields of its own.
#[repr(C, packed(1))]
#[derive(Clone, Copy, Default)]
pub struct SliceH264Short {
    pub bs_nal_unit_data_location: u32,
    pub slice_bytes_in_buffer: u32,
    pub w_bad_slice_chopping: u16,
}

/// Appends one access unit's slices to a fresh buffer as Annex-B NAL units (fresh start codes,
/// emulation-prevention bytes inside the copied ranges preserved — the same packing `vk_decode`
/// uses) and returns each slice's `(offset, length)` in that buffer. DXVA/D3D12VA expects the
/// bitstream buffer laid out exactly this way; the short slice-control entries point at it.
pub fn pack_h264_slices(au: &[u8], info: &PictureInfo) -> Result<(Vec<u8>, Vec<(u32, u32)>)> {
    let mut packed = Vec::new();
    let mut ranges = Vec::with_capacity(info.slices.len());
    for slice in &info.slices {
        let nal = au
            .get(slice.nal_range.clone())
            .ok_or(D3d12DecodeError::Overflow)?;
        let start = u32::try_from(packed.len()).map_err(|_| D3d12DecodeError::Overflow)?;
        packed.extend_from_slice(&[0, 0, 0, 1]);
        packed.extend_from_slice(nal);
        let len = u32::try_from(4 + nal.len()).map_err(|_| D3d12DecodeError::Overflow)?;
        ranges.push((start, len));
    }
    Ok((packed, ranges))
}

/// Builds the `DXVA_Slice_H264_Short` array for `pack_h264_slices` output. `wBadSliceChopping`
/// stays 0: Phase-1 slice ranges are whole NAL units, never chopped.
pub fn build_h264_slice_control(ranges: &[(u32, u32)]) -> Vec<SliceH264Short> {
    ranges
        .iter()
        .map(|&(offset, len)| SliceH264Short {
            bs_nal_unit_data_location: offset,
            slice_bytes_in_buffer: len,
            w_bad_slice_chopping: 0,
        })
        .collect()
}

/// Pure `DXVA_PicParams_H264` builder: `info` is Phase 1's picture, `all_refs` every DPB
/// reference slot (the post-allocation DPB contents, not the active-count-truncated default
/// lists — a slice-header ref-list modification may select any DPB reference, so DXVA's single
/// combined `RefFrameList` must carry them all), `curr_slot` the DPB slot this picture decodes
/// into (its `CurrPic` index, excluded from the references), `dpb_capacity` the DPB slot count
/// the `CurrPic`/`RefFrameList` indices address as surfaces, and `bottom_poc_by_slot` each
/// slot's bottom-field POC (`None`/missing falls back to the top-field POC). The driver derives
/// L0/L1 from this list (applying any slice-header modifications it parses from the bitstream),
/// so `PictureInfo`'s explicit `ref_list_modification_*` entries are not translated (there is
/// no field for them). Fields Phase 1 does not mirror stay zero with documented meaning: slice
/// groups (`num_slice_groups_minus1`/`slice_group_map_type`/`SliceGroupMap` — PPS slice-group
/// data is not in `H264Params`; assumed absent, as in the bundled streams),
/// `non_existing_frame_flags` (DPB lists only existing pictures), and
/// `residual_colour_transform_flag` (mirrors `separate_colour_plane_flag`, the FFmpeg mapping).
pub fn build_h264_pic_params(
    info: &PictureInfo,
    all_refs: &[RefFrame],
    curr_slot: usize,
    dpb_capacity: usize,
    bottom_poc_by_slot: &[Option<i32>],
    feedback: u32,
) -> Result<PicParamsH264> {
    let h264 = info
        .params
        .h264
        .as_ref()
        .ok_or(D3d12DecodeError::BadParams(
            "picture carries no H.264 session parameters",
        ))?;
    // Deduplicated reference entries in the caller's order, current slot excluded.
    let mut refs: Vec<RefFrame> = Vec::new();
    for reference in all_refs {
        if reference.slot != curr_slot && !refs.iter().any(|seen| seen.slot == reference.slot) {
            refs.push(*reference);
        }
    }
    if refs.len() > 16 {
        return Err(D3d12DecodeError::BadParams(
            "more than 16 references cannot be expressed in DXVA_PicParams_H264",
        ));
    }
    if refs.iter().any(|reference| reference.slot >= dpb_capacity) {
        return Err(D3d12DecodeError::BadParams(
            "reference slot outside the DPB capacity cannot be indexed in DXVA_PicParams_H264",
        ));
    }
    let frame_height_in_mbs_minus1 = ((2 - u32::from(h264.frame_mbs_only_flag))
        .checked_mul(
            u32::from(h264.pic_height_in_map_units_minus1)
                .checked_add(1)
                .ok_or(D3d12DecodeError::Overflow)?,
        )
        .and_then(|mbs| mbs.checked_sub(1))
        .and_then(|v| u16::try_from(v).ok()))
    .ok_or(D3d12DecodeError::Overflow)?;
    fn set_bit(bits: u16, bit: u32, value: bool) -> u16 {
        if value { bits | (1 << bit) } else { bits }
    }
    let mut bits: u16 = 0;
    bits = set_bit(bits, 1, h264.mb_adaptive_frame_field_flag); // MbaffFrameFlag
    bits = set_bit(bits, 2, h264.separate_colour_plane_flag); // residual_colour_transform_flag
    bits = set_bit(bits, 3, info.slice_type == SliceKind::Sp); // sp_for_switch_flag
    bits |= ((info.params.chroma_format_idc.min(3) as u16) & 0b11) << 4; // chroma_format_idc
    bits = set_bit(bits, 6, info.is_reference); // RefPicFlag
    bits = set_bit(bits, 7, h264.constrained_intra_pred_flag);
    bits = set_bit(bits, 8, h264.weighted_pred_flag);
    bits |= ((h264.weighted_bipred_idc.min(3) as u16) & 0b11) << 9; // weighted_bipred_idc
    bits = set_bit(bits, 11, true); // MbsConsecutiveFlag: frame pictures are consecutive
    bits = set_bit(bits, 12, h264.frame_mbs_only_flag);
    bits = set_bit(bits, 13, h264.transform_8x8_mode_flag);
    // MinLumaBipredSize8x8Flag: level-derived (level >= 3.1, level_idc >= 31), as the
    // reference implementations set it — not derived from weighted_bipred_idc.
    bits = set_bit(bits, 14, info.params.level_idc >= 31);
    bits = set_bit(
        bits,
        15,
        matches!(info.slice_type, SliceKind::I | SliceKind::Si),
    ); // IntraPicFlag
    let mut pp = PicParamsH264::default();
    pp.w_frame_width_in_mbs_minus1 =
        u16::try_from(h264.pic_width_in_mbs_minus1).map_err(|_| D3d12DecodeError::Overflow)?;
    pp.w_frame_height_in_mbs_minus1 = frame_height_in_mbs_minus1;
    pp.curr_pic = h264_pic_entry(curr_slot as u32, false);
    // num_ref_frames is the SPS max_num_ref_frames (not the populated-entry count),
    // clamped to the DPB capacity the surfaces are indexed by.
    pp.num_ref_frames = (info.params.max_num_ref_frames as usize)
        .min(dpb_capacity)
        .min(16) as u8;
    pp.w_bit_fields = bits;
    pp.bit_depth_luma_minus8 = info.params.bit_depth_luma.saturating_sub(8);
    pp.bit_depth_chroma_minus8 = info.params.bit_depth_chroma.saturating_sub(8);
    // Reserved16Bits = 3 signals that the Qmatrix scaling lists are present, in the
    // spec's zigzag order (the order the parser stores them in).
    pp.reserved16_bits = 3;
    pp.status_report_feedback_number = feedback;
    for (entry, reference) in refs.iter().enumerate() {
        pp.ref_frame_list[entry] = h264_pic_entry(
            reference.slot as u32,
            reference.long_term_frame_idx.is_some(),
        );
        let bottom_poc = bottom_poc_by_slot
            .get(reference.slot)
            .copied()
            .flatten()
            .unwrap_or(reference.poc);
        pp.field_order_cnt_list[entry] = [reference.poc, bottom_poc];
        // Long-term entries carry their long_term_frame_idx in FrameNumList.
        let frame_num = reference.long_term_frame_idx.unwrap_or(reference.frame_num);
        pp.frame_num_list[entry] =
            u16::try_from(frame_num).map_err(|_| D3d12DecodeError::Overflow)?;
        // UsedForReferenceFlags carries two bits per entry; a frame reference is 3.
        pp.used_for_reference_flags |= 3u32 << (2 * entry as u32);
    }
    for entry in refs.len()..16 {
        pp.ref_frame_list[entry] = 0xFF;
    }
    pp.curr_field_order_cnt = [info.poc, info.poc + info.delta_poc_bottom];
    pp.pic_init_qs_minus26 = h264.pic_init_qs_minus26;
    pp.chroma_qp_index_offset = h264.chroma_qp_index_offset;
    pp.second_chroma_qp_index_offset = h264.second_chroma_qp_index_offset;
    // ContinuationFlag must be set, or the driver ignores every field after it.
    pp.continuation_flag = 1;
    pp.pic_init_qp_minus26 = h264.pic_init_qp_minus26;
    pp.num_ref_idx_l0_active_minus1 = info.num_ref_idx_l0_active.saturating_sub(1);
    pp.num_ref_idx_l1_active_minus1 = info.num_ref_idx_l1_active.saturating_sub(1);
    pp.frame_num = u16::try_from(info.frame_num).map_err(|_| D3d12DecodeError::Overflow)?;
    pp.log2_max_frame_num_minus4 = h264.log2_max_frame_num_minus4;
    pp.pic_order_cnt_type = h264.pic_order_cnt_type;
    pp.log2_max_pic_order_cnt_lsb_minus4 = h264.log2_max_pic_order_cnt_lsb_minus4;
    pp.delta_pic_order_always_zero_flag = u8::from(h264.delta_pic_order_always_zero_flag);
    pp.direct_8x8_inference_flag = u8::from(h264.direct_8x8_inference_flag);
    pp.entropy_coding_mode_flag = u8::from(h264.entropy_coding_mode_flag);
    pp.pic_order_present_flag = u8::from(h264.bottom_field_pic_order_in_frame_present_flag);
    pp.deblocking_filter_control_present_flag =
        u8::from(h264.deblocking_filter_control_present_flag);
    pp.redundant_pic_cnt_present_flag = u8::from(h264.redundant_pic_cnt_present_flag);
    Ok(pp)
}

/// Pure `DXVA_Qmatrix_H264` builder from `info`'s resolved PPS scaling lists (see the struct's
/// gap note on the two 8x8 slots).
pub fn build_h264_qmatrix(info: &PictureInfo) -> Result<QmatrixH264> {
    let h264 = info
        .params
        .h264
        .as_ref()
        .ok_or(D3d12DecodeError::BadParams(
            "picture carries no H.264 session parameters",
        ))?;
    Ok(QmatrixH264 {
        scaling_lists_4x4: h264.pps_scaling_lists_4x4,
        scaling_lists_8x8: [h264.pps_scaling_lists_8x8[0], h264.pps_scaling_lists_8x8[1]],
    })
}

/// The `D3D12_VIDEO_DECODE_PROFILE_*` GUID for a codec/bit-depth pair, or `None` where this
/// phase accepts no profile (H.264 is 8-bit 4:2:0 only here; HEVC GUIDs are mapped for the
/// probe record but `Session` refuses HEVC pictures — see the module header).
#[cfg(windows)]
pub fn decode_profile_guid(codec: Codec, bit_depth_luma: u8) -> Option<windows_core::GUID> {
    use windows::Win32::Media::MediaFoundation as mf;
    match (codec, bit_depth_luma) {
        (Codec::H264, 8) => Some(mf::D3D12_VIDEO_DECODE_PROFILE_H264),
        (Codec::Hevc, 8) => Some(mf::D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN),
        (Codec::Hevc, 10) => Some(mf::D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10),
        _ => None,
    }
}

/// The sizing parameters a session's pools/heaps/DPB are created with, stored at open:
/// the SPS/PPS ids plus the coded extent, `max_num_ref_frames`, and the frame-number
/// width. A later same-id SPS with different sizing would decode into old-sized
/// textures/heap, so [`SessionSizing::check`] refuses any mismatch — ids alone are
/// not the session identity. Pure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionSizing {
    pub sps_id: u8,
    pub pps_id: u8,
    pub coded_width: u32,
    pub coded_height: u32,
    pub max_num_ref_frames: u32,
    pub log2_max_frame_num_minus4: u8,
}

impl SessionSizing {
    pub fn from_params(params: &CodecParams) -> Result<Self> {
        let h264 = params.h264.as_ref().ok_or(D3d12DecodeError::BadParams(
            "H.264 session parameters are missing",
        ))?;
        Ok(Self {
            sps_id: h264.sps_id,
            pps_id: h264.pps_id,
            coded_width: params.coded_width,
            coded_height: params.coded_height,
            max_num_ref_frames: params.max_num_ref_frames,
            log2_max_frame_num_minus4: h264.log2_max_frame_num_minus4,
        })
    }

    /// Refuses `params` when any sizing parameter differs from the open-time ones.
    pub fn check(&self, params: &CodecParams) -> Result<()> {
        if Self::from_params(params)? != *self {
            return Err(D3d12DecodeError::BadParams(
                "parameter-set sizing change needs a new D3D12VA session \
                 (coded size / max_num_ref_frames / log2_max_frame_num changed)",
            ));
        }
        Ok(())
    }
}

/// `D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED`'s value
/// (verified against the pinned windows crate's constant in the tests).
const REFERENCE_ONLY_ALLOCATIONS_REQUIRED: i32 = 4;

/// Whether a probed configuration must be refused at open: decode tier below 2
/// (tier 1 lacks the motion-vector/reference semantics this session submits), or
/// reference-only allocations required (this session allocates output surfaces in
/// the decoder heap). Capturing the probe without gating it would silently decode
/// on a configuration the driver did not offer. Pure (`tier`/`flags` are the raw
/// probe values).
fn decode_tier_refusal(decode_tier: i32, configuration_flags: i32) -> Option<&'static str> {
    if decode_tier < 2 {
        Some("D3D12 video decode tier below 2 is not supported by this session")
    } else if configuration_flags & REFERENCE_ONLY_ALLOCATIONS_REQUIRED != 0 {
        Some(
            "adapter requires reference-only allocations, which this session \
             (output surfaces in the decoder heap) does not implement",
        )
    } else {
        None
    }
}

/// Whether a poisoned session must refuse this picture: poisoned and not an IDR
/// (an IDR clears the DPB in `apply_picture`, so it reopens the session). Pure.
fn poisoned_blocks(poisoned: bool, is_idr: bool) -> bool {
    poisoned && !is_idr
}

/// The session parameters every open checks first: H.264, 8-bit 4:2:0, frame pictures only
/// (field-picture POC/ref semantics are not mirrored for DXVA here), the SPS/PPS ids, the coded
/// extent the pools are made at, and the frame-number width the DPB is sized with.
fn open_params(params: &CodecParams) -> Result<(u8, u8, u32, u32, u32, u32)> {
    if params.codec != Codec::H264 {
        return Err(D3d12DecodeError::BadParams(
            "only H.264 sessions open in Phase 3 (HEVC pic-params are absent from the windows crate; see module header)",
        ));
    }
    if params.chroma_format_idc != 1 || params.bit_depth_luma != 8 || params.bit_depth_chroma != 8 {
        return Err(D3d12DecodeError::BadParams(
            "only 8-bit 4:2:0 H.264 opens in Phase 3",
        ));
    }
    let h264 = params.h264.as_ref().ok_or(D3d12DecodeError::BadParams(
        "H.264 session parameters are missing",
    ))?;
    if !h264.frame_mbs_only_flag {
        return Err(D3d12DecodeError::BadParams(
            "field pictures are not supported in Phase 3 (DXVA field flags are not mirrored)",
        ));
    }
    Ok((
        h264.sps_id,
        h264.pps_id,
        params.coded_width,
        params.coded_height,
        params.max_num_ref_frames,
        u32::from(h264.log2_max_frame_num_minus4),
    ))
}

/// Tracks the session fence value most recently signalled, so staging-buffer reuse can
/// wait the previous submit before overwriting it (the single mapped upload buffer is
/// read asynchronously by the GPU until its fence completes). Pure, so the wait-or-not
/// decision is testable without a GPU; `None` until the first submit, when the wait is
/// zero-cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubmittedFence(Option<u64>);

impl SubmittedFence {
    /// The fence value a reusing submit must wait first, or `None` if nothing is
    /// outstanding (no submit yet).
    fn wait_target(self) -> Option<u64> {
        self.0
    }

    /// Records a just-signalled fence value as the outstanding submit.
    fn record(&mut self, value: u64) {
        self.0 = Some(value);
    }
}

/// Number of transient output resources behind the DPB slots: one per slot plus two, so
/// every shown picture can lease a distinct transient while decoding continues into the
/// DPB (see the module header's presenter bridge). Pure.
fn transient_output_count(dpb_slots: usize) -> usize {
    dpb_slots + 2
}

/// First unleased transient-ring entry at or after `next` (lease counters live beside the
/// DPB resources in `counters[base..base + count]`), or `None` when every transient is
/// leased — the `PipelineFull` decision, made before any DPB state is touched. Pure
/// apart from the counters themselves.
fn pick_transient_from(
    counters: &[Arc<AtomicUsize>],
    base: usize,
    count: usize,
    next: usize,
) -> Option<usize> {
    if count == 0 {
        return None;
    }
    (0..count).find_map(|step| {
        let index = base + (next + step) % count;
        (counters[index].load(Ordering::Acquire) == 0).then_some(index)
    })
}
/// The distinct slot indices the default lists name, L0 first (deduplicated). Pure.
fn listed_slots(lists: &RefLists) -> Vec<usize> {
    let mut listed: Vec<usize> = Vec::new();
    for reference in lists.l0.iter().chain(lists.l1.iter()) {
        if !listed.contains(&reference.slot) {
            listed.push(reference.slot);
        }
    }
    listed
}

/// The DPB slots one list's `ref_pic_list_modification` entries name for `info`,
/// resolved against `all_refs` (every short- and long-term DPB reference) per
/// H.264 §8.2.4.3 on a frame picture: `pred` starts at the current picture number
/// and each idc 0/1 entry steps it by `abs_diff_pic_num_minus1 + 1` (modulo
/// `MaxFrameNum`) to the short-term picture it names, idc 2 names the long-term
/// picture with that `long_term_pic_num`, idc 3 ends the list. `None` when any
/// entry cannot be resolved to a slot (unknown idc, over-range step, or a named
/// picture absent from the DPB): the caller then refuses visibly instead of
/// guessing a victim. Pure.
fn modification_target_slots(
    mods: &[RefPicListModification],
    info: &PictureInfo,
    all_refs: &[RefFrame],
    max_frame_num: u32,
) -> Option<Vec<usize>> {
    let mask = max_frame_num - 1;
    let mut pred = info.frame_num & mask;
    let mut targets: Vec<usize> = Vec::new();
    for modification in mods {
        match modification.modification_of_pic_nums_idc {
            0 | 1 => {
                let diff = modification.abs_diff_pic_num_minus1.checked_add(1)?;
                if diff > max_frame_num {
                    return None;
                }
                pred = if modification.modification_of_pic_nums_idc == 0 {
                    pred.wrapping_sub(diff) & mask
                } else {
                    pred.wrapping_add(diff) & mask
                };
                let slot = all_refs
                    .iter()
                    .find(|reference| {
                        reference.long_term_frame_idx.is_none() && reference.frame_num == pred
                    })?
                    .slot;
                if !targets.contains(&slot) {
                    targets.push(slot);
                }
            }
            2 => {
                let slot = all_refs
                    .iter()
                    .find(|reference| {
                        reference.long_term_frame_idx == Some(modification.long_term_pic_num)
                    })?
                    .slot;
                if !targets.contains(&slot) {
                    targets.push(slot);
                }
            }
            3 => break,
            _ => return None,
        }
    }
    Some(targets)
}

/// Every slot `info`'s slice-header ref-list modifications (L0 and L1) name, or
/// `None` when any entry cannot be resolved against `all_refs`. Pure.
fn modification_slots(info: &PictureInfo, all_refs: &[RefFrame]) -> Option<Vec<usize>> {
    if info.ref_list_modification_l0.is_empty() && info.ref_list_modification_l1.is_empty() {
        return Some(Vec::new());
    }
    let max_frame_num = 1u32
        .checked_shl(u32::from(info.params.h264.as_ref()?.log2_max_frame_num_minus4) + 4)
        .filter(|max| *max >= 2)?;
    let mut slots = modification_target_slots(
        &info.ref_list_modification_l0,
        info,
        all_refs,
        max_frame_num,
    )?;
    for slot in modification_target_slots(
        &info.ref_list_modification_l1,
        info,
        all_refs,
        max_frame_num,
    )? {
        if !slots.contains(&slot) {
            slots.push(slot);
        }
    }
    Some(slots)
}

/// Makes room for `info`'s allocation without evicting a protected slot,
/// mirroring `Dpb::allocate`'s eviction order exactly (`Dpb::apply_picture` has
/// no exclude-set; its allocator evicts the lowest-POC transient first, then
/// the lowest-POC short-term picture, and never a long-term picture):
///
/// - With a transient occupant present, do nothing: the allocator itself evicts
///   a transient, which no default list and no modification can name, so every
///   protected reference survives untouched. Pre-freeing a short-term picture
///   here would free a still-referenced picture the allocator would have kept.
/// - With no transient, free the lowest-POC short-term slot that is neither
///   listed (`listed`) nor named by this picture's ref-list modifications, so
///   the insert takes the empty slot exactly as the allocator would have chosen.
/// - With neither a transient nor an unprotected short-term slot (or a
///   modification that cannot be resolved), refuse with
///   [`D3d12DecodeError::ReferenceEvicted`] before any DPB mutation.
///
/// Pure DPB bookkeeping; no-op unless the pool is full (an IDR clears the pool
/// in `apply_picture` regardless).
fn make_room_for_listed(dpb: &mut Dpb, info: &PictureInfo, listed: &[usize]) -> Result<()> {
    if info.is_idr || dpb.len() < dpb.capacity() {
        return Ok(());
    }
    let all = dpb.default_ref_lists(info.frame_num, u32::MAX, u32::MAX);
    if dpb.len() > all.l0.len() {
        // Occupied slots beyond every short-/long-term reference are transients:
        // `Dpb::allocate` evicts one before any short-term picture, so no
        // listed or modification-targeted reference can be replaced.
        return Ok(());
    }
    let mut protected: Vec<usize> = listed.to_vec();
    for slot in modification_slots(info, &all.l0).ok_or(D3d12DecodeError::ReferenceEvicted)? {
        if !protected.contains(&slot) {
            protected.push(slot);
        }
    }
    let victim = all
        .l0
        .iter()
        .filter(|reference| {
            reference.long_term_frame_idx.is_none() && !protected.contains(&reference.slot)
        })
        .min_by_key(|reference| reference.poc);
    let Some(victim) = victim else {
        return Err(D3d12DecodeError::ReferenceEvicted);
    };
    let victim = *victim;
    if dpb.slot_of(victim.frame_num) == Some(victim.slot) && dpb.free(victim.frame_num) {
        Ok(())
    } else {
        Err(D3d12DecodeError::ReferenceEvicted)
    }
}

/// Whether `apply_picture` replaced a listed reference with the current picture:
/// the listed slot is now the current picture's slot while naming a different
/// picture (frame number or POC). Pure.
fn listed_replaced_by_current(info: &PictureInfo, lists: &RefLists, slot_index: usize) -> bool {
    lists.l0.iter().chain(lists.l1.iter()).any(|reference| {
        reference.slot == slot_index
            && (reference.frame_num != info.frame_num || reference.poc != info.poc)
    })
}

/// The `ReferenceFrames` texture array is indexed by DPB slot: entry `i` is slot
/// `i`'s resource and `NumTexture2Ds` is the DPB capacity, because the DXVA
/// `CurrPic`/`RefFrameList` indices the driver dereferences are slot numbers
/// (including the current picture at its own slot). Pure.
fn reference_texture_slots(capacity: usize) -> Vec<usize> {
    (0..capacity).collect()
}

/// The presenter-fence value a transient reuse must wait: the last value allocated
/// to that transient (`next_value - 1`), and only when the presenter actually
/// copied (signalled) that lease — a lease dropped from the picture queue without
/// a presenter copy leaves nothing reading the transient, so reuse waits nothing.
/// Pure.
fn presenter_copy_wait_target(copied: bool, next_value: u64) -> Option<u64> {
    copied
        .then(|| next_value.saturating_sub(1))
        .filter(|value| *value > 0)
}

/// Bitstream upload-buffer capacity; one access unit's packed slices must fit.
const BITSTREAM_CAPACITY: u64 = 16 << 20;
/// Bounded fence wait for [`Session::wait`] (mirrors `vk_decode`'s gate).
const WAIT: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(windows)]
mod session_impl {
    use super::*;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_FORMAT_UNKNOWN, DXGI_RATIONAL,
        DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};
    use windows::Win32::Media::MediaFoundation as mf;
    use windows::core::{GUID, IUnknown, Interface};

    fn win<T>(result: windows_core::Result<T>, what: &str) -> Result<T> {
        result.map_err(|e| D3d12DecodeError::Windows(format!("{what}: {e}")))
    }

    /// What `CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_SUPPORT)` answered for one
    /// configuration — logged verbatim by callers rather than guessed from.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Probe {
        pub support_flags: mf::D3D12_VIDEO_DECODE_SUPPORT_FLAGS,
        pub configuration_flags: mf::D3D12_VIDEO_DECODE_CONFIGURATION_FLAGS,
        pub decode_tier: mf::D3D12_VIDEO_DECODE_TIER,
    }

    impl Probe {
        /// Whether the configuration is supported at all.
        pub fn is_supported(&self) -> bool {
            self.support_flags
                .contains(mf::D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED)
        }
    }

    /// Probes one decode configuration on `video_device` (the `ID3D12VideoDevice` QI'd from the
    /// session device). Returns the verbatim caps; support itself is the caller's check.
    pub fn probe_support(
        video_device: &mf::ID3D12VideoDevice,
        configuration: &mf::D3D12_VIDEO_DECODE_CONFIGURATION,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Probe> {
        let mut support = mf::D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT {
            NodeIndex: 0,
            Configuration: *configuration,
            Width: width,
            Height: height,
            DecodeFormat: format,
            FrameRate: DXGI_RATIONAL {
                Numerator: 0,
                Denominator: 1,
            },
            BitRate: 0,
            SupportFlags: mf::D3D12_VIDEO_DECODE_SUPPORT_FLAG_NONE,
            ConfigurationFlags: mf::D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_NONE,
            DecodeTier: mf::D3D12_VIDEO_DECODE_TIER_NOT_SUPPORTED,
        };
        win(
            unsafe {
                video_device.CheckFeatureSupport(
                    mf::D3D12_FEATURE_VIDEO_DECODE_SUPPORT,
                    ptr::addr_of_mut!(support).cast::<std::ffi::c_void>(),
                    std::mem::size_of::<mf::D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT>() as u32,
                )
            },
            "CheckFeatureSupport(VIDEO_DECODE_SUPPORT)",
        )?;
        Ok(Probe {
            support_flags: support.SupportFlags,
            configuration_flags: support.ConfigurationFlags,
            decode_tier: support.DecodeTier,
        })
    }

    /// A presenter's lease on one decoded output resource: while any lease of a transient
    /// is alive the transient ring never reuses it. `fence_value` is the session fence value
    /// the transient-copy submit signalled — pixels in the transient are final at that
    /// value (the decode fence completed before the copy was even submitted; see the
    /// module header). The lease never aliases a DPB slot, so eviction/reuse of the slot
    /// the picture decoded into cannot overwrite a shown picture.
    pub struct OutputLease {
        resource: ID3D12Resource,
        device: ID3D12Device,
        fence: ID3D12Fence,
        counters: Arc<AtomicUsize>,
        fence_value: u64,
        /// Per-transient fence the presenter signals after its D3D11 copy out of
        /// this lease's resource; the session waits it before reusing the
        /// transient (see the module header's presenter bridge).
        presenter_fence: ID3D12Fence,
        presenter_fence_value: u64,
        /// Set by the presenter once its copy + signal are submitted; shared with
        /// the session's per-transient bookkeeping so reuse knows whether a
        /// signal is outstanding at all (a queue-dropped lease never copies).
        presenter_copied: Arc<AtomicBool>,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    }

    impl OutputLease {
        /// The session fence value signalling this picture's decode.
        pub fn fence_value(&self) -> u64 {
            self.fence_value
        }

        /// The coded extent of the leased resource (the pool texture's size).
        pub fn width(&self) -> u32 {
            self.width
        }

        /// The coded height of the leased resource.
        pub fn height(&self) -> u32 {
            self.height
        }

        /// The leased resource's format (NV12 for the 8-bit sessions this phase opens).
        pub fn format(&self) -> DXGI_FORMAT {
            self.format
        }

        /// Waits (bounded, [`WAIT`]) until the session fence reaches this lease's value: the
        /// caller's ordering point before it opens the shared handle on another device (the
        /// presenter), mirroring [`Session::wait`] for a lease that outlives the session call.
        pub fn wait(&self) -> Result<()> {
            let deadline = Instant::now() + WAIT;
            loop {
                let completed = unsafe { self.fence.GetCompletedValue() };
                if completed >= self.fence_value {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(D3d12DecodeError::Timeout);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// The decoded picture's transient resource (NV12/P010, coded extent), copied from
        /// the DPB slot after decode. Its state after the copy submit is `COMMON` — the
        /// state the pre-transient-copy design left transient outputs in, unchanged for the
        /// presenter's shared-handle open.
        pub fn resource(&self) -> &ID3D12Resource {
            &self.resource
        }

        /// The fence value the presenter signals on this lease's per-transient
        /// fence after its D3D11 copy out of the leased resource.
        pub fn presenter_fence_value(&self) -> u64 {
            self.presenter_fence_value
        }

        fn export_fence(&self, fence: &ID3D12Fence, what: &str) -> Result<HANDLE> {
            // GENERIC_ALL: the presenter needs signal/wait access to the shared fence.
            const GENERIC_ALL: u32 = 0x1000_0000;
            win(
                unsafe {
                    self.device.CreateSharedHandle(
                        fence,
                        None,
                        GENERIC_ALL,
                        windows_core::PCWSTR::null(),
                    )
                },
                what,
            )
        }

        /// An NT handle for the session fence (created `D3D12_FENCE_FLAG_SHARED`),
        /// for the presenter to open as an `ID3D11Fence` and wait
        /// (`ID3D11DeviceContext4::Wait`) before copying. Caller owns the handle.
        pub fn shared_fence_handle(&self) -> Result<HANDLE> {
            self.export_fence(&self.fence, "CreateSharedHandle(session fence)")
        }

        /// An NT handle for this lease's per-transient presenter fence, for the
        /// presenter to open as an `ID3D11Fence` and signal after its copy.
        /// Caller owns the handle.
        pub fn presenter_fence_shared_handle(&self) -> Result<HANDLE> {
            self.export_fence(&self.presenter_fence, "CreateSharedHandle(presenter fence)")
        }

        /// Records that the presenter's D3D11 copy from this lease is submitted
        /// and its signal queued behind it, so the session's transient reuse
        /// waits the presenter fence instead of overwriting the copy's source.
        pub fn mark_presenter_copy_signalled(&self) {
            self.presenter_copied.store(true, Ordering::Release);
        }

        /// An NT handle for the resource (pool resources are `D3D12_HEAP_FLAG_SHARED`), for the
        /// future presenter bridge: open it as an `ID3D11Texture2D` on the presenter device
        /// (same adapter). The handle stays owned by the caller.
        pub fn shared_handle(&self) -> Result<HANDLE> {
            // GENERIC_ALL: the presenter needs read/sample access to the shared texture.
            const GENERIC_ALL: u32 = 0x1000_0000;
            win(
                unsafe {
                    self.device.CreateSharedHandle(
                        &self.resource,
                        None,
                        GENERIC_ALL,
                        windows_core::PCWSTR::null(),
                    )
                },
                "CreateSharedHandle(output resource)",
            )
        }
    }

    impl Drop for OutputLease {
        fn drop(&mut self) {
            self.counters.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Tracked D3D12 state of one pool resource (video states only; barriers are recorded on
    /// the video-decode list around each `DecodeFrame`).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ResourceState {
        DecodeWrite,
        DecodeRead,
        Common,
        CopySource,
        CopyDest,
    }

    impl ResourceState {
        fn d3d12(self) -> D3D12_RESOURCE_STATES {
            match self {
                Self::DecodeWrite => D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE,
                Self::DecodeRead => D3D12_RESOURCE_STATE_VIDEO_DECODE_READ,
                Self::Common => D3D12_RESOURCE_STATE_COMMON,
                Self::CopySource => D3D12_RESOURCE_STATE_COPY_SOURCE,
                Self::CopyDest => D3D12_RESOURCE_STATE_COPY_DEST,
            }
        }
    }

    /// A live D3D12VA H.264 session: device + video device, video-decode queue (plus the
    /// direct queue the DPB-to-transient copy runs on), decoder + decoder heap (DPB),
    /// slot/transient resource pools, one upload bitstream buffer and one fence signalled
    /// per submit. Not thread-safe; one session per stream, in-order submits. Creating the
    /// session touches the GPU driver (device/decoder creation); decoding through it is
    /// the ignored-test path only in this wave.
    pub struct Session {
        #[allow(dead_code)]
        video_device: mf::ID3D12VideoDevice,
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        copy_queue: ID3D12CommandQueue,
        decoder: mf::ID3D12VideoDecoder,
        decoder_heap: mf::ID3D12VideoDecoderHeap,
        fence: ID3D12Fence,
        fence_next: u64,
        /// Last signalled fence value: the staging buffer (and, during the copy, the DPB
        /// slot) may not be overwritten until the GPU passes it.
        last_fence: SubmittedFence,
        feedback: u32,
        #[allow(dead_code)]
        configuration: mf::D3D12_VIDEO_DECODE_CONFIGURATION,
        dpb: Dpb,
        /// Per-slot bottom-field POC recorded at `apply_picture` time (`RefFrame`
        /// carries only the top POC; `dpb.rs` is owned elsewhere, so the map lives
        /// here, indexed by slot and overwritten on slot reuse).
        bottom_poc_by_slot: Vec<Option<i32>>,
        /// DPB slot resources first (`dpb.capacity()`), then the transient ring
        /// (`transient_count` entries, [`transient_output_count`]).
        resources: Vec<ID3D12Resource>,
        states: Vec<ResourceState>,
        counters: Vec<Arc<AtomicUsize>>,
        /// Per-transient presenter fences (shared), aligned to the transient ring:
        /// the presenter signals `presenter_fence_next[i] - 1` after copying lease
        /// `i` out, and reuse of slot `i` waits it. `presenter_copied[i]` is the
        /// flag that lease shares (replaced fresh at each lease).
        presenter_fences: Vec<ID3D12Fence>,
        presenter_fence_next: Vec<u64>,
        presenter_copied: Vec<Arc<AtomicBool>>,
        transient_count: usize,
        next_transient: usize,
        bitstream: ID3D12Resource,
        bitstream_mapped: *mut u8,
        /// Open-time sizing identity; any later mismatch is refused (see
        /// [`SessionSizing`]).
        sizing: SessionSizing,
        /// Set by a `PipelineFull` drop (the dropped AU may be a reference the
        /// DPB never saw); cleared by the next IDR. See [`poisoned_blocks`].
        poisoned: bool,
        format: DXGI_FORMAT,
        /// Allocators/lists of submitted-but-not-yet-pruned pictures, retired by fence value.
        retired: Vec<(ID3D12CommandAllocator, ID3D12CommandList, u64)>,
    }

    // SAFETY: the mapped upload pointer is only dereferenced from `&mut self` submits.
    unsafe impl Send for Session {}

    fn texture_desc(width: u32, height: u32, format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        }
    }

    fn default_heap() -> D3D12_HEAP_PROPERTIES {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        }
    }

    impl Session {
        /// Opens a session on a device this session creates on adapter 0 (the ignored-test and
        /// measurement path; a presenter-lent device goes through [`Session::open_on_device`]).
        pub fn open(params: &CodecParams) -> Result<Self> {
            let factory: IDXGIFactory1 =
                win(unsafe { CreateDXGIFactory1() }, "CreateDXGIFactory1")?;
            let adapter: IDXGIAdapter1 =
                win(unsafe { factory.EnumAdapters1(0) }, "EnumAdapters1(0)")?;
            let adapter_unknown: IUnknown = win(adapter.cast(), "adapter QI to IUnknown")?;
            let mut device: Option<ID3D12Device> = None;
            win(
                unsafe { D3D12CreateDevice(&adapter_unknown, D3D_FEATURE_LEVEL_11_0, &mut device) },
                "D3D12CreateDevice(adapter 0)",
            )?;
            let device = device.ok_or_else(|| {
                D3d12DecodeError::Windows("D3D12CreateDevice returned no device".into())
            })?;
            Self::open_on_device(device, params)
        }

        /// Opens a session on `device` (the presenter's adapter device: QI'd to
        /// `ID3D12VideoDevice`, probed, and given a video-decode queue/decoder/heap/pools).
        /// Refuses visibly when the configuration is unsupported.
        pub fn open_on_device(device: ID3D12Device, params: &CodecParams) -> Result<Self> {
            let (_sps_id, _pps_id, width, height, max_refs, log2_frame_num) = open_params(params)?;
            let sizing = SessionSizing::from_params(params)?;
            let format = if params.bit_depth_luma > 8 {
                DXGI_FORMAT_P010
            } else {
                DXGI_FORMAT_NV12
            };
            let profile: GUID = decode_profile_guid(Codec::H264, params.bit_depth_luma).ok_or(
                D3d12DecodeError::BadParams("no D3D12 decode profile for these parameters"),
            )?;
            let configuration = mf::D3D12_VIDEO_DECODE_CONFIGURATION {
                DecodeProfile: profile,
                BitstreamEncryption: mf::D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE,
                InterlaceType: mf::D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE,
            };
            let video_device: mf::ID3D12VideoDevice =
                win(device.cast(), "device QI to ID3D12VideoDevice")?;
            let probe = probe_support(&video_device, &configuration, width, height, format)?;
            if !probe.is_supported() {
                let mf::D3D12_VIDEO_DECODE_SUPPORT_FLAGS(flags) = probe.support_flags;
                let mf::D3D12_VIDEO_DECODE_TIER(tier) = probe.decode_tier;
                return unsupported(format!(
                    "D3D12VA H.264 decode unsupported on this adapter (support_flags={flags:#x}, tier={tier}, configuration_flags={:?})",
                    probe.configuration_flags.0
                ));
            }
            // Gate the probed tier/configuration: a supported-but-tier-1 or
            // reference-only configuration is refused visibly (sticky FFmpeg
            // fallback in the pipeline), never silently decoded against.
            if let Some(why) = decode_tier_refusal(probe.decode_tier.0, probe.configuration_flags.0)
            {
                return unsupported(format!(
                    "D3D12VA H.264 decode refused on this adapter ({why}; tier={}, configuration_flags={:#x})",
                    probe.decode_tier.0, probe.configuration_flags.0
                ));
            }
            let queue: ID3D12CommandQueue = win(
                unsafe {
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE,
                        Priority: 0,
                        Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                        NodeMask: 0,
                    })
                },
                "CreateCommandQueue(VIDEO_DECODE)",
            )?;
            // The DPB-to-transient copy runs here: a video-decode list cannot record a
            // texture copy, and this session's copy is submitted only after the decode
            // fence has completed on the CPU (see `decode_picture`).
            let copy_queue: ID3D12CommandQueue = win(
                unsafe {
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        Priority: 0,
                        Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                        NodeMask: 0,
                    })
                },
                "CreateCommandQueue(DIRECT)",
            )?;
            let decoder: mf::ID3D12VideoDecoder = win(
                unsafe {
                    video_device.CreateVideoDecoder(&mf::D3D12_VIDEO_DECODER_DESC {
                        NodeMask: 0,
                        Configuration: configuration,
                    })
                },
                "CreateVideoDecoder(H264)",
            )?;
            let dpb = Dpb::new(max_refs, 1u32 << (log2_frame_num + 4));
            let decoder_heap: mf::ID3D12VideoDecoderHeap = win(
                unsafe {
                    video_device.CreateVideoDecoderHeap(&mf::D3D12_VIDEO_DECODER_HEAP_DESC {
                        NodeMask: 0,
                        Configuration: configuration,
                        DecodeWidth: width,
                        DecodeHeight: height,
                        Format: format,
                        FrameRate: DXGI_RATIONAL {
                            Numerator: 0,
                            Denominator: 1,
                        },
                        BitRate: 0,
                        MaxDecodePictureBufferCount: dpb.capacity() as u32,
                    })
                },
                "CreateVideoDecoderHeap",
            )?;
            // Resource pools: DPB slots first (created in VIDEO_DECODE_WRITE, the output
            // state `DecodeFrame` writes), then the transient ring (created in COMMON,
            // moved to COPY_DEST only around its copy-in). Heap-flag SHARED on both so
            // leases can export NT handles for the presenter.
            let transient_count = transient_output_count(dpb.capacity());
            let count = dpb.capacity() + transient_count;
            let mut resources = Vec::with_capacity(count);
            for _ in 0..dpb.capacity() {
                let mut resource: Option<ID3D12Resource> = None;
                win(
                    unsafe {
                        device.CreateCommittedResource(
                            &default_heap(),
                            D3D12_HEAP_FLAG_SHARED,
                            &texture_desc(width, height, format),
                            D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE,
                            None,
                            &mut resource,
                        )
                    },
                    "CreateCommittedResource(DPB slot texture)",
                )?;
                resources.push(resource.ok_or_else(|| {
                    D3d12DecodeError::Windows("DPB slot creation returned no resource".into())
                })?);
            }
            for _ in 0..transient_count {
                let mut resource: Option<ID3D12Resource> = None;
                win(
                    unsafe {
                        device.CreateCommittedResource(
                            &default_heap(),
                            D3D12_HEAP_FLAG_SHARED,
                            &texture_desc(width, height, format),
                            D3D12_RESOURCE_STATE_COMMON,
                            None,
                            &mut resource,
                        )
                    },
                    "CreateCommittedResource(transient texture)",
                )?;
                resources.push(resource.ok_or_else(|| {
                    D3d12DecodeError::Windows(
                        "transient texture creation returned no resource".into(),
                    )
                })?);
            }
            let mut bitstream: Option<ID3D12Resource> = None;
            win(
                unsafe {
                    device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_UPLOAD,
                            ..default_heap()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Alignment: 0,
                            Width: BITSTREAM_CAPACITY,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: D3D12_RESOURCE_FLAG_NONE,
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut bitstream,
                    )
                },
                "CreateCommittedResource(bitstream buffer)",
            )?;
            let bitstream = bitstream.ok_or_else(|| {
                D3d12DecodeError::Windows("bitstream buffer creation returned no resource".into())
            })?;
            let mut mapped: *mut std::ffi::c_void = ptr::null_mut();
            win(
                unsafe { bitstream.Map(0, None, Some(&mut mapped)) },
                "Map(bitstream buffer)",
            )?;
            if mapped.is_null() {
                return Err(D3d12DecodeError::Windows(
                    "bitstream buffer mapped null".into(),
                ));
            }
            // SHARED: the presenter opens this fence as an ID3D11Fence on its device
            // and waits it (Context4::Wait) before copying a lease out.
            let fence: ID3D12Fence = win(
                unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) },
                "CreateFence",
            )?;
            let mut presenter_fences = Vec::with_capacity(transient_count);
            for _ in 0..transient_count {
                presenter_fences.push(win(
                    unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) },
                    "CreateFence(presenter)",
                )?);
            }
            let mut states = vec![ResourceState::DecodeWrite; dpb.capacity()];
            states.resize(count, ResourceState::Common);
            let bottom_poc_by_slot = vec![None; dpb.capacity()];
            Ok(Self {
                video_device,
                device,
                queue,
                copy_queue,
                decoder,
                decoder_heap,
                fence,
                fence_next: 0,
                last_fence: SubmittedFence::default(),
                feedback: 0,
                configuration,
                states,
                counters: (0..count).map(|_| Arc::new(AtomicUsize::new(0))).collect(),
                presenter_fences,
                presenter_fence_next: vec![1; transient_count],
                presenter_copied: (0..transient_count)
                    .map(|_| Arc::new(AtomicBool::new(false)))
                    .collect(),
                resources,
                bottom_poc_by_slot,
                dpb,
                transient_count,
                next_transient: 0,
                bitstream,
                bitstream_mapped: mapped.cast::<u8>(),
                sizing,
                poisoned: false,
                format,
                retired: Vec::new(),
            })
        }

        fn pick_transient(&self) -> Option<usize> {
            pick_transient_from(
                &self.counters,
                self.dpb.capacity(),
                self.transient_count,
                self.next_transient,
            )
        }

        fn prune_retired(&mut self) {
            let completed = unsafe { self.fence.GetCompletedValue() };
            self.retired.retain(|(_, _, value)| *value > completed);
        }

        fn transition(
            barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
            resource: &ID3D12Resource,
            from: ResourceState,
            to: ResourceState,
        ) {
            if from == to {
                return;
            }
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from.d3d12(),
                        StateAfter: to.d3d12(),
                    }),
                },
            });
        }

        /// Decodes one access unit (`au` + its Phase-1 `info`) and returns its lease on a
        /// transient output copied from the picture's DPB slot. The picture is placed
        /// in the DPB after its default lists are taken (matching the stateless
        /// contract), guarded so allocation cannot evict a listed reference
        /// ([`D3d12DecodeError::ReferenceEvicted`] if it did); the submitted
        /// `RefFrameList` then carries every post-allocation DPB reference. Two
        /// bounded fence waits happen here, both inside the
        /// session so callers never race its staging/slot reuse: before the new AU is
        /// staged into the single upload buffer, the previous submit's fence is waited
        /// (zero-cost when nothing is outstanding); after the decode submit, its fence is
        /// waited before the DPB-to-transient copy is submitted (the copy cannot ride the
        /// video-decode list — see the module header). The caller waits the returned
        /// lease's fence via [`OutputLease::wait`] (the presenter does; [`Session::wait`]
        /// stays available for fence values the session signalled).
        pub fn decode_picture(&mut self, au: &[u8], info: &PictureInfo) -> Result<OutputLease> {
            let h264 = info
                .params
                .h264
                .as_ref()
                .ok_or(D3d12DecodeError::BadParams(
                    "picture carries no H.264 session parameters",
                ))?;
            // Ids alone are not the session identity: a same-id SPS with different
            // coded size / max refs / log2 would decode into old-sized pools.
            self.sizing.check(&info.params)?;
            if poisoned_blocks(self.poisoned, info.is_idr) {
                return Err(D3d12DecodeError::Poisoned);
            }
            if info.is_idr {
                // An IDR clears the DPB in `apply_picture`; a PipelineFull below
                // re-poisons before anything is marked.
                self.poisoned = false;
            }
            if !h264.frame_mbs_only_flag {
                return Err(D3d12DecodeError::BadParams(
                    "field pictures are not supported in Phase 3",
                ));
            }
            // Pack slices and stage them in the upload buffer (256-byte size alignment).
            let (packed, ranges) = pack_h264_slices(au, info)?;
            let padded = packed.len().div_ceil(256) * 256;
            if padded as u64 > BITSTREAM_CAPACITY {
                return unsupported(format!(
                    "access unit packs to {padded} bytes, over the {BITSTREAM_CAPACITY}-byte bitstream buffer"
                ));
            }
            // Reserve the transient output before anything mutates: a PipelineFull
            // return leaves the DPB untouched (no fence waited on, staging
            // untouched) — every picture now leases a transient, reference ones
            // included. But the dropped AU may be a reference the DPB never sees
            // while the parser's POC advances past it, so the session is poisoned:
            // the next non-IDR is refused fatally instead of decoding against a
            // DPB with a hole in it (an IDR clears the poison).
            let transient_index = match self.pick_transient() {
                Some(index) => index,
                None => {
                    self.poisoned = true;
                    return Err(D3d12DecodeError::PipelineFull);
                }
            };
            // Serialize staging reuse on GPU completion: the previous submit may still be
            // reading the single mapped upload buffer, so wait its fence (bounded,
            // [`Session::wait`]) before overwriting it below. Zero-cost when no submit is
            // outstanding (first picture).
            if let Some(previous) = self.last_fence.wait_target() {
                self.wait(previous)?;
            }
            let lists = self.dpb.default_ref_lists(
                info.frame_num,
                u32::from(info.num_ref_idx_l0_active),
                u32::from(info.num_ref_idx_l1_active),
            );
            // `apply_picture` has no exclude-set: make room first, mirroring the
            // allocator's transient-first eviction and protecting listed and
            // modification-targeted slots, so its allocator cannot evict a
            // protected reference. No safe victim refuses here, before any DPB
            // mutation; the post-hoc check below stays as a backstop. Either way
            // the refusal is fatal to the session (visible fallback), never a
            // silent submit against a wrong reference — the Vulkan guard.
            make_room_for_listed(&mut self.dpb, info, &listed_slots(&lists))?;
            let slot_index = self.dpb.apply_picture(info)?;
            if listed_replaced_by_current(info, &lists, slot_index) {
                return Err(D3d12DecodeError::ReferenceEvicted);
            }
            self.bottom_poc_by_slot[slot_index] =
                Some(info.poc.saturating_add(info.delta_poc_bottom));
            // `RefFrameList` carries every post-allocation DPB reference (any
            // slice-header modification may select one), excluding the current
            // slot; the builder also excludes it defensively.
            let post_lists = self
                .dpb
                .default_ref_lists(info.frame_num, u32::MAX, u32::MAX);
            let mut all_refs: Vec<RefFrame> = Vec::new();
            for reference in post_lists.l0.iter().chain(post_lists.l1.iter()) {
                if reference.slot != slot_index
                    && !all_refs.iter().any(|seen| seen.slot == reference.slot)
                {
                    all_refs.push(*reference);
                }
            }
            self.next_transient =
                (transient_index - self.dpb.capacity() + 1) % self.transient_count;
            // Every picture decodes into its DPB slot (the `CurrPic` surface in the pic
            // params); the lease below is the transient copied from it after decode.
            let output_index = slot_index;
            // SAFETY: staging buffer is ours, upload-heap, mapped for the session's life; this
            // call is the only writer.
            unsafe {
                ptr::copy_nonoverlapping(packed.as_ptr(), self.bitstream_mapped, packed.len());
                if padded > packed.len() {
                    ptr::write_bytes(
                        self.bitstream_mapped.add(packed.len()),
                        0,
                        padded - packed.len(),
                    );
                }
            }
            // Barrier slots: every DPB reference surface read by this decode.
            let reference_slots: Vec<usize> =
                all_refs.iter().map(|reference| reference.slot).collect();
            self.feedback = self.feedback.wrapping_add(1);
            let mut pic_params = build_h264_pic_params(
                info,
                &all_refs,
                slot_index,
                self.dpb.capacity(),
                &self.bottom_poc_by_slot,
                self.feedback,
            )?;
            let mut qmatrix = build_h264_qmatrix(info)?;
            let slice_control = build_h264_slice_control(&ranges);
            // Command list + barriers (references to READ, output to WRITE).
            self.prune_retired();
            let allocator: ID3D12CommandAllocator = win(
                unsafe {
                    self.device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE)
                },
                "CreateCommandAllocator(VIDEO_DECODE)",
            )?;
            let list: mf::ID3D12VideoDecodeCommandList = win(
                unsafe {
                    self.device.CreateCommandList(
                        0,
                        D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE,
                        &allocator,
                        None::<&ID3D12PipelineState>,
                    )
                },
                "CreateCommandList(VIDEO_DECODE)",
            )?;
            let mut barriers = Vec::new();
            for &slot in &reference_slots {
                Self::transition(
                    &mut barriers,
                    &self.resources[slot],
                    self.states[slot],
                    ResourceState::DecodeRead,
                );
            }
            Self::transition(
                &mut barriers,
                &self.resources[output_index],
                self.states[output_index],
                ResourceState::DecodeWrite,
            );
            if !barriers.is_empty() {
                unsafe { list.ResourceBarrier(&barriers) };
            }
            // ReferenceFrames arrays are slot-indexed (entry `slot` = that slot's
            // resource, the current picture included at its slot), because the
            // driver dereferences `ppTexture2Ds` by the DXVA `CurrPic`/
            // `RefFrameList` slot indices — a compacted list would swap or
            // overrun references. Valid through Execute below.
            let texture_slots = reference_texture_slots(self.dpb.capacity());
            let mut ref_resources: Vec<Option<ID3D12Resource>> = texture_slots
                .iter()
                .map(|&s| Some(self.resources[s].clone()))
                .collect();
            let mut ref_subresources: Vec<u32> = vec![0; texture_slots.len()];
            let mut ref_heaps: Vec<Option<mf::ID3D12VideoDecoderHeap>> = texture_slots
                .iter()
                .map(|_| Some(self.decoder_heap.clone()))
                .collect();
            let mut input = mf::D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS::default();
            input.CompressedBitstream = mf::D3D12_VIDEO_DECODE_COMPRESSED_BITSTREAM {
                pBuffer: std::mem::ManuallyDrop::new(Some(self.bitstream.clone())),
                Offset: 0,
                Size: padded as u64,
            };
            input.pHeap = std::mem::ManuallyDrop::new(Some(self.decoder_heap.clone()));
            input.ReferenceFrames = mf::D3D12_VIDEO_DECODE_REFERENCE_FRAMES {
                NumTexture2Ds: texture_slots.len() as u32,
                ppTexture2Ds: ref_resources.as_mut_ptr(),
                pSubresources: ref_subresources.as_mut_ptr(),
                ppHeaps: ref_heaps.as_mut_ptr(),
            };
            let frame_argument = |argument: &mut mf::D3D12_VIDEO_DECODE_FRAME_ARGUMENT,
                                  ty: mf::D3D12_VIDEO_DECODE_ARGUMENT_TYPE,
                                  data: *mut std::ffi::c_void,
                                  size: u32| {
                argument.Type = ty;
                argument.Size = size;
                argument.pData = data;
            };
            frame_argument(
                &mut input.FrameArguments[0],
                mf::D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS,
                ptr::addr_of_mut!(pic_params).cast::<std::ffi::c_void>(),
                std::mem::size_of::<PicParamsH264>() as u32,
            );
            frame_argument(
                &mut input.FrameArguments[1],
                mf::D3D12_VIDEO_DECODE_ARGUMENT_TYPE_INVERSE_QUANTIZATION_MATRIX,
                ptr::addr_of_mut!(qmatrix).cast::<std::ffi::c_void>(),
                std::mem::size_of::<QmatrixH264>() as u32,
            );
            frame_argument(
                &mut input.FrameArguments[2],
                mf::D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL,
                slice_control.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
                (slice_control.len() * std::mem::size_of::<SliceH264Short>()) as u32,
            );
            input.NumFrameArguments = 3;
            let mut output = mf::D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS {
                pOutputTexture2D: std::mem::ManuallyDrop::new(Some(
                    self.resources[output_index].clone(),
                )),
                OutputSubresource: 0,
                ConversionArguments: mf::D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS::default(),
            };
            unsafe { list.DecodeFrame(&self.decoder, &output, &input) };
            // Post-decode barrier: the DPB slot becomes VIDEO_DECODE_READ — readable as a
            // reference by later decodes, and the state the copy below transitions it from
            // (COPY_SOURCE) and back to, reference picture or not (a non-reference slot is
            // DPB-transient occupant bookkeeping; no reference list ever names it).
            let after = ResourceState::DecodeRead;
            let mut after_barriers = Vec::new();
            Self::transition(
                &mut after_barriers,
                &self.resources[output_index],
                ResourceState::DecodeWrite,
                after,
            );
            if !after_barriers.is_empty() {
                unsafe { list.ResourceBarrier(&after_barriers) };
            }
            // Capture the Close result, release every ManuallyDrop clone unconditionally,
            // then propagate: an early `?` on Close leaked one clone per argument/barrier.
            let close = win(unsafe { list.Close() }, "video command list Close");
            // Release the ManuallyDrop clones taken for the argument structs (DecodeFrame
            // has copied them into the recording, and ResourceBarrier likewise; dropping
            // the recording clones here releases exactly those, once, whether or not the
            // list is executed).
            // SAFETY: each ManuallyDrop below holds the single clone taken for argument
            // recording; dropping it releases exactly that clone, once.
            unsafe {
                std::mem::ManuallyDrop::drop(&mut input.CompressedBitstream.pBuffer);
                std::mem::ManuallyDrop::drop(&mut input.pHeap);
                std::mem::ManuallyDrop::drop(&mut output.pOutputTexture2D);
            }
            for barrier in barriers.iter_mut().chain(after_barriers.iter_mut()) {
                // SAFETY: `barrier` is one we built above; its Transition union arm is live.
                let transition = unsafe {
                    &mut *ptr::addr_of_mut!(barrier.Anonymous.Transition)
                        .cast::<D3D12_RESOURCE_TRANSITION_BARRIER>()
                };
                // SAFETY: as above — one clone per barrier, dropped once.
                unsafe { std::mem::ManuallyDrop::drop(&mut transition.pResource) };
            }
            close?;
            let command_list: ID3D12CommandList = win(list.cast(), "cast to ID3D12CommandList")?;
            unsafe {
                self.queue
                    .ExecuteCommandLists(&[Some(command_list.clone())])
            };
            self.fence_next += 1;
            let decode_fence_value = self.fence_next;
            win(
                unsafe { self.queue.Signal(&self.fence, decode_fence_value) },
                "queue Signal",
            )?;
            self.last_fence.record(decode_fence_value);
            self.retired
                .push((allocator, command_list, decode_fence_value));
            for &slot in &reference_slots {
                self.states[slot] = ResourceState::DecodeRead;
            }
            self.states[output_index] = after;

            // Transient copy (HIGH-3): the lease must never alias the DPB slot, or the
            // next allocation that evicts this slot would overwrite a picture still being
            // shown. The copy cannot ride the video-decode list (its vtable has no texture
            // copy — see the module header), so it is submitted on the direct queue after
            // a bounded CPU wait for the decode fence. Barrier states are the ones this
            // module already records for pool resources: the slot leaves decode in
            // VIDEO_DECODE_READ (above) and re-enters it after the copy; the transient
            // rests in COMMON and visits COPY_DEST only around the copy-in — the GPU
            // test's readback list transitions a decoded resource the same way
            // (DecodeRead -> COMMON -> COPY_SOURCE there; a single DecodeRead ->
            // COPY_SOURCE transition here, the direct pair). Because the copy is
            // submitted only once the decode fence completed, no later decode can reuse
            // the slot before the copy has read it, and the slot is then free for DPB
            // reuse regardless of the transient's lease.
            self.wait(decode_fence_value)?;
            // Transient reuse waits the presenter's D3D11 copy of the previous
            // lease on this transient (its Signal is queued behind that copy):
            // without it the copy-in below could overwrite the transient while
            // the D3D11 presenter still reads it. A previous lease dropped
            // without a presenter copy signalled nothing and waits nothing.
            let transient_slot = transient_index - self.dpb.capacity();
            if let Some(target) = presenter_copy_wait_target(
                self.presenter_copied[transient_slot].load(Ordering::Acquire),
                self.presenter_fence_next[transient_slot],
            ) {
                Self::wait_fence(&self.presenter_fences[transient_slot], target)?;
            }
            let copy_allocator: ID3D12CommandAllocator = win(
                unsafe {
                    self.device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                },
                "CreateCommandAllocator(DIRECT)",
            )?;
            let copy_list: ID3D12GraphicsCommandList = win(
                unsafe {
                    self.device.CreateCommandList(
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        &copy_allocator,
                        None::<&ID3D12PipelineState>,
                    )
                },
                "CreateCommandList(DIRECT)",
            )?;
            let mut copy_barriers = Vec::new();
            Self::transition(
                &mut copy_barriers,
                &self.resources[output_index],
                ResourceState::DecodeRead,
                ResourceState::CopySource,
            );
            Self::transition(
                &mut copy_barriers,
                &self.resources[transient_index],
                ResourceState::Common,
                ResourceState::CopyDest,
            );
            unsafe { copy_list.ResourceBarrier(&copy_barriers) };
            let mut src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(self.resources[output_index].clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(
                    self.resources[transient_index].clone(),
                )),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            unsafe { copy_list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            let mut copy_after_barriers = Vec::new();
            Self::transition(
                &mut copy_after_barriers,
                &self.resources[output_index],
                ResourceState::CopySource,
                ResourceState::DecodeRead,
            );
            Self::transition(
                &mut copy_after_barriers,
                &self.resources[transient_index],
                ResourceState::CopyDest,
                ResourceState::Common,
            );
            unsafe { copy_list.ResourceBarrier(&copy_after_barriers) };
            // Same Close discipline as the decode list: capture, drop the ManuallyDrop
            // clones (copy locations and barriers — CopyTextureRegion/ResourceBarrier
            // copied them into the recording), then propagate.
            let copy_close = win(unsafe { copy_list.Close() }, "copy command list Close");
            // SAFETY: each holds the single clone taken above for recording, dropped once.
            unsafe {
                std::mem::ManuallyDrop::drop(&mut src.pResource);
                std::mem::ManuallyDrop::drop(&mut dst.pResource);
            }
            for barrier in copy_barriers
                .iter_mut()
                .chain(copy_after_barriers.iter_mut())
            {
                // SAFETY: `barrier` is one we built above; its Transition union arm is live.
                let transition = unsafe {
                    &mut *ptr::addr_of_mut!(barrier.Anonymous.Transition)
                        .cast::<D3D12_RESOURCE_TRANSITION_BARRIER>()
                };
                // SAFETY: as above — one clone per barrier, dropped once.
                unsafe { std::mem::ManuallyDrop::drop(&mut transition.pResource) };
            }
            copy_close?;
            let copy_command_list: ID3D12CommandList =
                win(copy_list.cast(), "cast copy list to ID3D12CommandList")?;
            unsafe {
                self.copy_queue
                    .ExecuteCommandLists(&[Some(copy_command_list.clone())])
            };
            self.fence_next += 1;
            let fence_value = self.fence_next;
            win(
                unsafe { self.copy_queue.Signal(&self.fence, fence_value) },
                "copy queue Signal",
            )?;
            self.last_fence.record(fence_value);
            self.retired
                .push((copy_allocator, copy_command_list, fence_value));
            // The slot is restored to DecodeRead by the copy's after-barriers (already the
            // tracked state); the transient rests in COMMON for the presenter's open.
            self.states[transient_index] = ResourceState::Common;
            self.counters[transient_index].fetch_add(1, Ordering::AcqRel);
            // Allocate this lease's presenter-fence value and its fresh copied
            // flag (the previous lease's flag was consumed by the reuse wait above).
            let presenter_fence_value = self.presenter_fence_next[transient_slot];
            self.presenter_fence_next[transient_slot] += 1;
            let presenter_copied = Arc::new(AtomicBool::new(false));
            self.presenter_copied[transient_slot] = presenter_copied.clone();
            // SAFETY: the transient resource is live on this device; GetDesc is a plain read.
            let desc = unsafe { self.resources[transient_index].GetDesc() };
            Ok(OutputLease {
                resource: self.resources[transient_index].clone(),
                device: self.device.clone(),
                fence: self.fence.clone(),
                counters: self.counters[transient_index].clone(),
                fence_value,
                presenter_fence: self.presenter_fences[transient_slot].clone(),
                presenter_fence_value,
                presenter_copied,
                width: desc.Width.min(u64::from(u32::MAX)) as u32,
                height: desc.Height,
                format: self.format,
            })
        }

        /// Waits (bounded, [`WAIT`]) until `fence` reaches `value`.
        fn wait_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
            let deadline = Instant::now() + WAIT;
            loop {
                let completed = unsafe { fence.GetCompletedValue() };
                if completed >= value {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(D3d12DecodeError::Timeout);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// Waits (bounded, [`WAIT`]) until the session fence reaches `value`.
        pub fn wait(&self, value: u64) -> Result<()> {
            Self::wait_fence(&self.fence, value)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::latency_bench::H264_CLIP;
        use crate::native_decode::Parser;

        /// NEVER RUN on this host (AMD Windows driver crashes on new decode paths; see the
        /// module header). On a known-good host: opens adapter 0, decodes the clip's first AU
        /// (IDR, self-referencing its DPB slot), copies the output to a readback buffer on a
        /// direct queue and asserts non-zero pixels at the coded extent.
        #[test]
        #[ignore = "GPU decode: run only on a known-good host, never the AMD Windows build host"]
        fn gpu_decode_first_h264_au_readback() {
            let clip = crate::mp4::read(H264_CLIP).expect("bundled H264 clip");
            let au = &clip.samples[0];
            let mut parser = Parser::new();
            let info = parser
                .parse_access_unit(Codec::H264, au)
                .expect("first AU parses");
            let mut session = Session::open(&info.params).expect("adapter 0 D3D12VA session");
            let lease = session.decode_picture(au, &info).expect("decode first AU");
            session.wait(lease.fence_value()).expect("decode fence");

            // SAFETY: the pool resource is live on the session device.
            let pool_desc = unsafe { session.resources[0].GetDesc() };
            let desc = texture_desc(pool_desc.Width as u32, pool_desc.Height, session.format);
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total: u64 = 0;
            unsafe {
                session.device.GetCopyableFootprints(
                    &desc,
                    0,
                    1,
                    0,
                    Some(ptr::addr_of_mut!(footprint)),
                    None,
                    None,
                    Some(&mut total),
                )
            };
            let mut readback: Option<ID3D12Resource> = None;
            win(
                unsafe {
                    session.device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_READBACK,
                            ..default_heap()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Alignment: 0,
                            Width: total,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: D3D12_RESOURCE_FLAG_NONE,
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut readback,
                    )
                },
                "CreateCommittedResource(readback)",
            )
            .expect("readback buffer");
            let readback = readback.expect("readback resource");
            let copy_queue: ID3D12CommandQueue = win(
                unsafe {
                    session
                        .device
                        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                            Priority: 0,
                            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                            NodeMask: 0,
                        })
                },
                "CreateCommandQueue(DIRECT)",
            )
            .expect("copy queue");
            let allocator: ID3D12CommandAllocator = win(
                unsafe {
                    session
                        .device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                },
                "CreateCommandAllocator(DIRECT)",
            )
            .expect("copy allocator");
            let list: ID3D12GraphicsCommandList = win(
                unsafe {
                    session.device.CreateCommandList(
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        &allocator,
                        None::<&ID3D12PipelineState>,
                    )
                },
                "CreateCommandList(DIRECT)",
            )
            .expect("copy list");
            let mut barriers = Vec::new();
            // The lease resource is the session's transient output, resting in COMMON
            // after its copy-in — no DecodeRead transition applies to it any more.
            // COMMON -> COPY_SOURCE for the copy source.
            let mut copy_barrier = D3D12_RESOURCE_BARRIER::default();
            copy_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            copy_barrier.Anonymous.Transition =
                std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(lease.resource.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COMMON,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                });
            barriers.push(copy_barrier);
            unsafe { list.ResourceBarrier(&barriers) };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(lease.resource.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            unsafe { list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            win(unsafe { list.Close() }, "copy list Close").expect("close copy list");
            let list_any: ID3D12CommandList = win(list.cast(), "cast copy list").expect("cast");
            unsafe { copy_queue.ExecuteCommandLists(&[Some(list_any)]) };
            win(
                unsafe { copy_queue.Signal(&session.fence, lease.fence_value() + 1) },
                "copy Signal",
            )
            .expect("signal copy fence");
            session.wait(lease.fence_value() + 1).expect("copy fence");
            let mut mapped: *mut std::ffi::c_void = ptr::null_mut();
            win(
                unsafe { readback.Map(0, None, Some(&mut mapped)) },
                "Map(readback)",
            )
            .expect("map readback");
            let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize) };
            let nonzero = bytes.iter().filter(|&&b| b != 0).count();
            unsafe { readback.Unmap(0, None) };
            assert!(
                nonzero > 0,
                "decoded IDR readback is all zero ({total} bytes)"
            );
        }
    }
}

#[cfg(windows)]
pub use session_impl::{OutputLease, Probe, Session, probe_support};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_bench::H264_CLIP;
    use crate::native_decode::Parser;

    #[test]
    fn fence_waits_are_bounded_at_five_seconds() {
        // Session::wait and OutputLease::wait share this bound (the presenter's fence wait
        // must never block the presenting thread indefinitely on a wedged decode device).
        assert_eq!(WAIT, std::time::Duration::from_secs(5));
    }

    #[test]
    fn staging_reuse_waits_nothing_until_a_submit_is_outstanding() {
        // HIGH-2: the first submit stages with no wait at all; every later submit waits
        // exactly the most recently signalled fence before overwriting the staging buffer.
        let mut last = SubmittedFence::default();
        assert_eq!(last.wait_target(), None, "no outstanding submit, no wait");
        last.record(1);
        assert_eq!(last.wait_target(), Some(1));
        last.record(2);
        assert_eq!(last.wait_target(), Some(2), "tracks the latest submit only");
    }

    #[test]
    fn transient_ring_is_sized_slots_plus_two() {
        assert_eq!(transient_output_count(1), 3);
        assert_eq!(transient_output_count(4), 6);
        assert_eq!(transient_output_count(16), 18);
    }

    #[test]
    fn transient_pick_skips_leased_takes_returned_and_reports_full() {
        use std::sync::atomic::Ordering as AtomicOrdering;
        // Two DPB-slot counters in front of a 3-entry transient ring (base 2).
        let counters: Vec<Arc<AtomicUsize>> =
            (0..5).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let pick = |next: usize| pick_transient_from(&counters, 2, 3, next);
        assert_eq!(pick(0), Some(2), "first free transient");
        assert_eq!(pick(1), Some(3), "round-robin hint honoured");
        counters[2].fetch_add(1, AtomicOrdering::AcqRel);
        assert_eq!(pick(0), Some(3), "leased transient is skipped");
        counters[3].fetch_add(1, AtomicOrdering::AcqRel);
        counters[4].fetch_add(1, AtomicOrdering::AcqRel);
        assert_eq!(pick(0), None, "every transient leased: PipelineFull");
        counters[3].fetch_sub(1, AtomicOrdering::AcqRel);
        assert_eq!(
            pick(0),
            Some(3),
            "a returned (dropped lease) transient is taken"
        );
        assert_eq!(
            pick_transient_from(&counters, 2, 0, 0),
            None,
            "empty ring is full"
        );
    }

    #[test]
    fn dxva_struct_sizes_match_the_packed_sdk_layout() {
        assert_eq!(std::mem::size_of::<PicParamsH264>(), 1040);
        assert_eq!(std::mem::size_of::<QmatrixH264>(), 224);
        assert_eq!(std::mem::size_of::<SliceH264Short>(), 10);
        assert_eq!(std::mem::align_of::<PicParamsH264>(), 1);
    }

    #[test]
    fn pic_params_mirror_the_clip_sps_pps_and_dpb_lists() {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let mut dpb = Dpb::new(4, 16);
        // AU 0 (IDR): no references yet.
        let au0 = &clip.samples[0];
        let info0 = parser.parse_access_unit(Codec::H264, au0).unwrap();
        let lists0 = dpb.default_ref_lists(
            info0.frame_num,
            u32::from(info0.num_ref_idx_l0_active),
            u32::from(info0.num_ref_idx_l1_active),
        );
        let slot0 = dpb.apply_picture(&info0).unwrap();
        let pp0 = build_h264_pic_params(&info0, &lists0.l0, slot0, dpb.capacity(), &[], 1).unwrap();
        // Packed-struct fields are copied to locals before asserting (no references).
        let (frame_num0, width_mbs0, height_mbs0, used0, ref_list0) = (
            pp0.frame_num,
            pp0.w_frame_width_in_mbs_minus1,
            pp0.w_frame_height_in_mbs_minus1,
            pp0.used_for_reference_flags,
            pp0.ref_frame_list,
        );
        assert_eq!(frame_num0, info0.frame_num as u16);
        assert_eq!(
            pp0.num_ref_frames,
            (info0.params.max_num_ref_frames as usize)
                .min(dpb.capacity())
                .min(16) as u8,
            "num_ref_frames is the SPS bound clamped to the DPB capacity, even for an IDR"
        );
        assert_eq!(pp0.continuation_flag, 1, "post-flag fields are read");
        let reserved0 = pp0.reserved16_bits;
        assert_eq!(reserved0, 3, "scaling lists present (zigzag order)");
        assert_eq!(pp0.curr_pic, h264_pic_entry(slot0 as u32, false));
        assert_eq!(ref_list0[0], 0xFF, "unused entries are the 0xFF sentinel");
        assert_eq!(width_mbs0, 119, "1920/16-1");
        assert_eq!(height_mbs0, 67, "1088/16-1 (frame_mbs_only)");
        assert_eq!(used0, 0);
        // Bitfield word: frame_mbs_only (bit12) + consecutive (bit11) + ref pic (bit6) set.
        let bits0 = pp0.w_bit_fields;
        assert_eq!(bits0 & (1 << 12), 1 << 12);
        assert_eq!(bits0 & (1 << 11), 1 << 11);
        assert_eq!(bits0 & (1 << 6), 1 << 6);
        assert_eq!(
            pp0.log2_max_frame_num_minus4, 0,
            "clip wraps frame_num at 16"
        );

        // AU 1: references AU 0's slot.
        let au1 = &clip.samples[1];
        let info1 = parser.parse_access_unit(Codec::H264, au1).unwrap();
        let lists1 = dpb.default_ref_lists(
            info1.frame_num,
            u32::from(info1.num_ref_idx_l0_active),
            u32::from(info1.num_ref_idx_l1_active),
        );
        assert_eq!(lists1.l0.first().map(|r| r.slot), Some(slot0));
        let slot1 = dpb.apply_picture(&info1).unwrap();
        let pp1 = build_h264_pic_params(&info1, &lists1.l0, slot1, dpb.capacity(), &[], 2).unwrap();
        assert_eq!(
            pp1.num_ref_frames,
            (info1.params.max_num_ref_frames as usize)
                .min(dpb.capacity())
                .min(16) as u8
        );
        assert_eq!(pp1.ref_frame_list[0], h264_pic_entry(slot0 as u32, false));
        let (frame_nums1, field_order1, used1, curr_order1, feedback1) = (
            pp1.frame_num_list,
            pp1.field_order_cnt_list,
            pp1.used_for_reference_flags,
            pp1.curr_field_order_cnt,
            pp1.status_report_feedback_number,
        );
        assert_eq!(frame_nums1[0], info0.frame_num as u16);
        assert_eq!(field_order1[0], [info0.poc, info0.poc]);
        assert_eq!(used1, 3, "entry 0 is a frame reference: 3 << (2*0)");
        assert_eq!(
            pp1.ref_frame_list[1], 0xFF,
            "entries past the refs are sentinels"
        );
        assert_eq!(pp1.curr_pic, h264_pic_entry(slot1 as u32, false));
        assert_eq!(curr_order1[0], info1.poc);
        assert_eq!(feedback1, 2);
    }

    #[test]
    fn pic_params_core_dxva_fields_match_the_sdk_conventions() {
        // DXVA review regression: continuation flag, two-bit used-for-reference
        // flags, SPS num_ref_frames, 0xFF sentinels, long-term FrameNumList,
        // level-derived MinLumaBipredSize8x8Flag, Reserved16Bits=3, and the
        // per-slot bottom POC.
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        // AU 0 carries the SPS/PPS the parser caches for AU 1.
        let _au0 = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .unwrap();
        let mut info = parser
            .parse_access_unit(Codec::H264, &clip.samples[1])
            .unwrap();
        info.params.max_num_ref_frames = 12;
        info.params.level_idc = 42;
        info.params.h264.as_mut().unwrap().weighted_bipred_idc = 0;
        let refs = [
            RefFrame {
                slot: 2,
                frame_num: 7,
                poc: 14,
                long_term_frame_idx: None,
            },
            RefFrame {
                slot: 5,
                frame_num: 9,
                poc: 18,
                long_term_frame_idx: Some(3),
            },
        ];
        let mut bottoms = [None; 8];
        bottoms[2] = Some(16);
        let pp = build_h264_pic_params(&info, &refs, 0, 8, &bottoms, 7).unwrap();
        let (continuation, reserved, num_ref, ref_list, frame_nums, used, order, bits) = (
            pp.continuation_flag,
            pp.reserved16_bits,
            pp.num_ref_frames,
            pp.ref_frame_list,
            pp.frame_num_list,
            pp.used_for_reference_flags,
            pp.field_order_cnt_list,
            pp.w_bit_fields,
        );
        assert_eq!(continuation, 1, "driver must read the post-flag fields");
        assert_eq!(reserved, 3, "scaling lists present, spec zigzag order");
        assert_eq!(num_ref, 8, "SPS 12 clamped to the DPB capacity 8");
        assert_eq!(ref_list[0], h264_pic_entry(2, false));
        assert_eq!(
            ref_list[1],
            h264_pic_entry(5, true),
            "long-term associated flag"
        );
        assert!(
            ref_list[2..].iter().all(|&entry| entry == 0xFF),
            "unused entries are 0xFF sentinels: {ref_list:?}"
        );
        assert_eq!(frame_nums[0], 7, "short-term entry carries its frame_num");
        assert_eq!(
            frame_nums[1], 3,
            "long-term entry carries long_term_frame_idx"
        );
        assert_eq!(
            used,
            3 | (3 << 2),
            "two bits per entry, frame reference = 3"
        );
        assert_eq!(order[0], [14, 16], "slot-indexed bottom POC");
        assert_eq!(order[1], [18, 18], "no bottom recorded: bottom = top");
        assert_eq!(
            bits & (1 << 14),
            1 << 14,
            "MinLumaBipredSize8x8Flag is level-derived (42 >= 31), bipred_idc 0 notwithstanding"
        );
        // The same SPS against a capacity that admits it, and the level below 3.1.
        let pp_full = build_h264_pic_params(&info, &refs, 0, 16, &bottoms, 7).unwrap();
        assert_eq!(pp_full.num_ref_frames, 12);
        info.params.level_idc = 30;
        let pp_low = build_h264_pic_params(&info, &refs, 0, 8, &bottoms, 7).unwrap();
        assert_eq!(
            pp_low.w_bit_fields & (1 << 14),
            0,
            "level 3.0 clears MinLuma"
        );
        info.params.level_idc = 31;
        let pp_31 = build_h264_pic_params(&info, &refs, 0, 8, &bottoms, 7).unwrap();
        assert_eq!(pp_31.w_bit_fields & (1 << 14), 1 << 14);
    }

    /// A synthetic reference picture cloned from the clip's shape for the DPB
    /// eviction tests (identity and marking overridden; params are the clip's).
    fn synthetic_picture(frame_num: u32, poc: i32) -> PictureInfo {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let mut info = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .unwrap();
        info.frame_num = frame_num;
        info.poc = poc;
        info.poc_lsb = poc as u32;
        info.poc_msb = 0;
        info.delta_poc_bottom = 0;
        info.is_idr = false;
        info.is_reference = true;
        info.nal_ref_idc = 1;
        info.ref_marking = crate::native_decode::RefMarking {
            adaptive: false,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            ops: Vec::new(),
        };
        info
    }

    #[test]
    fn make_room_frees_an_unlisted_victim_so_listed_refs_survive() {
        // Capacity-clamped pool (3 slots), full of frames 0..3; the current picture
        // lists only frame 2. With no transient present, make_room must free the
        // lowest-POC unlisted victim (frame 0) before the insert — the allocator's
        // own second choice — leaving the listed frame 2 in place.
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&synthetic_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        let current = synthetic_picture(3, 6);
        let lists = dpb.default_ref_lists(3, 1, 0);
        assert_eq!(lists.l0.len(), 1);
        assert_eq!(lists.l0[0].frame_num, 2, "only the newest is listed");
        make_room_for_listed(&mut dpb, &current, &listed_slots(&lists)).unwrap();
        assert_eq!(dpb.slot_of(0), None, "the unlisted victim made room");
        assert!(dpb.slot_of(2).is_some(), "the listed reference survived");
        let slot = dpb.apply_picture(&current).unwrap();
        assert!(
            !listed_replaced_by_current(&current, &lists, slot),
            "no listed slot was replaced by the current picture"
        );
        assert!(dpb.slot_of(2).is_some());
    }

    #[test]
    fn make_room_prefers_the_transient_victim_the_allocator_would_evict() {
        // Full pool: a high-POC transient plus two short-term references. The
        // allocator evicts the transient first regardless of POC, so make_room
        // must free nothing itself — pre-freeing the lowest-POC short-term
        // picture (frame 1, the old behaviour) would evict a still-referenced
        // picture the allocator would have kept.
        let mut dpb = Dpb::new(3, 16);
        let mut transient = synthetic_picture(0, 100);
        transient.is_reference = false;
        transient.nal_ref_idc = 0;
        dpb.apply_picture(&transient).unwrap();
        dpb.apply_picture(&synthetic_picture(1, 0)).unwrap();
        dpb.apply_picture(&synthetic_picture(2, 2)).unwrap();
        let current = synthetic_picture(3, 6);
        let lists = dpb.default_ref_lists(3, 1, 0);
        assert_eq!(lists.l0[0].frame_num, 2, "only frame 2 is listed");
        make_room_for_listed(&mut dpb, &current, &listed_slots(&lists)).unwrap();
        assert!(
            dpb.slot_of(1).is_some(),
            "no short-term picture is pre-freed while a transient can go"
        );
        let slot = dpb.apply_picture(&current).unwrap();
        assert_eq!(dpb.slot_of(0), None, "the allocator evicted the transient");
        assert!(dpb.slot_of(1).is_some() && dpb.slot_of(2).is_some());
        assert!(!listed_replaced_by_current(&current, &lists, slot));
    }

    #[test]
    fn make_room_with_all_short_term_listed_frees_the_transient() {
        // Every short-term occupant is listed, but a transient is present: the
        // allocator's transient-first eviction makes room without touching a
        // listed reference, so make_room succeeds (no ReferenceEvicted).
        let mut dpb = Dpb::new(3, 16);
        dpb.apply_picture(&synthetic_picture(0, 0)).unwrap();
        dpb.apply_picture(&synthetic_picture(1, 2)).unwrap();
        let mut transient = synthetic_picture(2, 4);
        transient.is_reference = false;
        transient.nal_ref_idc = 0;
        dpb.apply_picture(&transient).unwrap();
        let current = synthetic_picture(3, 6);
        let lists = dpb.default_ref_lists(3, 2, 0);
        assert_eq!(lists.l0.len(), 2, "both short-term occupants are listed");
        make_room_for_listed(&mut dpb, &current, &listed_slots(&lists)).unwrap();
        let slot = dpb.apply_picture(&current).unwrap();
        assert_eq!(dpb.slot_of(2), None, "the transient made room");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(1).is_some());
        assert!(!listed_replaced_by_current(&current, &lists, slot));
    }

    #[test]
    fn make_room_protects_a_ref_list_modification_target() {
        // No transient; frame 2 is listed, and an L0 modification (idc 0,
        // abs_diff 3 from the current frame 3) names frame 0 — unlisted but
        // modification-targeted, so the victim must be frame 1, not frame 0.
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&synthetic_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        let mut current = synthetic_picture(3, 6);
        current.ref_list_modification_l0 = vec![RefPicListModification {
            modification_of_pic_nums_idc: 0,
            abs_diff_pic_num_minus1: 2,
            long_term_pic_num: 0,
        }];
        let lists = dpb.default_ref_lists(3, 1, 0);
        assert_eq!(lists.l0[0].frame_num, 2, "only frame 2 is listed");
        make_room_for_listed(&mut dpb, &current, &listed_slots(&lists)).unwrap();
        assert_eq!(
            dpb.slot_of(1),
            None,
            "the unprotected short-term victim went"
        );
        assert!(dpb.slot_of(0).is_some(), "the modification target survived");
        assert!(dpb.slot_of(2).is_some(), "the listed reference survived");
        let slot = dpb.apply_picture(&current).unwrap();
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(2).is_some());
        assert!(!listed_replaced_by_current(&current, &lists, slot));
    }

    #[test]
    fn make_room_with_no_safe_victim_refuses_before_any_mutation() {
        // Capacity 2, full, both occupants listed references, no transient: no
        // safe victim exists, so make_room refuses with ReferenceEvicted before
        // `apply_picture` can evict a listed picture into the current slot —
        // the caller never submits against a replaced reference, and the DPB
        // is left exactly as it was.
        let mut dpb = Dpb::new(2, 16);
        dpb.apply_picture(&synthetic_picture(0, 0)).unwrap();
        dpb.apply_picture(&synthetic_picture(1, 2)).unwrap();
        let current = synthetic_picture(2, 4);
        let lists = dpb.default_ref_lists(2, 2, 2);
        assert_eq!(lists.l0.len(), 2, "both occupants listed");
        assert!(
            matches!(
                make_room_for_listed(&mut dpb, &current, &listed_slots(&lists)),
                Err(D3d12DecodeError::ReferenceEvicted)
            ),
            "no safe victim must refuse fatally"
        );
        assert_eq!(dpb.len(), 2, "the refusal mutates nothing");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(1).is_some());
    }

    #[test]
    fn reference_texture_array_is_indexed_by_dpb_slot() {
        // Drivers dereference ppTexture2Ds by the DXVA PicEntry slot index, so
        // entry i must be slot i's resource for every slot (current included),
        // with NumTexture2Ds = capacity — never a compacted reference list.
        let slots = reference_texture_slots(6);
        assert_eq!(slots.len(), 6);
        for slot in 0..6 {
            assert_eq!(slots[slot], slot, "texture index {slot} is DPB slot {slot}");
        }
        assert!(reference_texture_slots(0).is_empty());
    }

    #[test]
    fn tier_and_reference_only_configurations_are_refused_at_open() {
        assert!(decode_tier_refusal(0, 0).is_some(), "tier NOT_SUPPORTED");
        assert!(
            decode_tier_refusal(1, 0).is_some(),
            "tier 1 is below the gate"
        );
        assert!(
            decode_tier_refusal(2, REFERENCE_ONLY_ALLOCATIONS_REQUIRED).is_some(),
            "reference-only allocations are not implemented by this session"
        );
        assert!(decode_tier_refusal(3, REFERENCE_ONLY_ALLOCATIONS_REQUIRED).is_some());
        assert_eq!(decode_tier_refusal(2, 0), None);
        assert_eq!(
            decode_tier_refusal(3, 1 | 2 | 8),
            None,
            "alignment/post-processing/resolution-change flags are accepted"
        );
    }

    #[test]
    fn same_id_sps_with_different_sizing_is_refused() {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let info = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .unwrap();
        let sizing = SessionSizing::from_params(&info.params).unwrap();
        assert!(sizing.check(&info.params).is_ok(), "open-time params pass");

        let mut wider = info.clone();
        wider.params.coded_width += 16;
        assert!(
            matches!(
                sizing.check(&wider.params),
                Err(D3d12DecodeError::BadParams(_))
            ),
            "same ids, wider coded size: refused"
        );
        let mut more_refs = info.clone();
        more_refs.params.max_num_ref_frames += 1;
        assert!(sizing.check(&more_refs.params).is_err(), "max refs changed");
        let mut wider_frame_num = info.clone();
        wider_frame_num
            .params
            .h264
            .as_mut()
            .unwrap()
            .log2_max_frame_num_minus4 += 1;
        assert!(
            sizing.check(&wider_frame_num.params).is_err(),
            "log2_max_frame_num changed"
        );
        let mut other_sps = info;
        other_sps.params.h264.as_mut().unwrap().sps_id = 9;
        assert!(sizing.check(&other_sps.params).is_err(), "sps id changed");
    }

    #[test]
    fn poisoned_session_refuses_non_idr_until_an_idr_clears_it() {
        assert!(
            poisoned_blocks(true, false),
            "non-IDR after a PipelineFull drop"
        );
        assert!(
            !poisoned_blocks(true, true),
            "an IDR clears the DPB and the poison"
        );
        assert!(!poisoned_blocks(false, false));
        assert!(!poisoned_blocks(false, true));
    }

    #[test]
    fn presenter_reuse_waits_only_a_signalled_copy() {
        // A lease the presenter copied signalled its allocated value: reuse waits
        // exactly that (next - 1). A lease dropped without a copy signalled
        // nothing: reuse waits nothing, or the decoder would stall on a fence
        // nobody will ever signal.
        assert_eq!(presenter_copy_wait_target(true, 1), None);
        assert_eq!(presenter_copy_wait_target(true, 2), Some(1));
        assert_eq!(presenter_copy_wait_target(true, 7), Some(6));
        assert_eq!(presenter_copy_wait_target(false, 1), None);
        assert_eq!(presenter_copy_wait_target(false, 7), None);
    }

    #[test]
    fn slice_packing_and_control_match_phase1_ranges() {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let au = &clip.samples[0];
        let info = parser.parse_access_unit(Codec::H264, au).unwrap();
        let (packed, ranges) = pack_h264_slices(au, &info).unwrap();
        let control = build_h264_slice_control(&ranges);
        assert_eq!(control.len(), info.slices.len());
        let mut expect_offset = 0u32;
        for (slice, entry) in info.slices.iter().zip(&control) {
            let (location, bytes, bad) = (
                entry.bs_nal_unit_data_location,
                entry.slice_bytes_in_buffer,
                entry.w_bad_slice_chopping,
            );
            assert_eq!(location, expect_offset);
            assert_eq!(
                bytes,
                (4 + (slice.nal_range.end - slice.nal_range.start)) as u32
            );
            assert_eq!(bad, 0);
            let at = location as usize;
            assert_eq!(&packed[at..at + 4], &[0, 0, 0, 1], "start code per slice");
            assert_eq!(
                packed[at + 4],
                0x65,
                "first slice is an IDR slice (nal_ref_idc=3, type 5)"
            );
            assert_eq!(
                &packed[at + 4..at + bytes as usize],
                &au[slice.nal_range.clone()],
                "packed bytes are the Phase-1 NAL range verbatim"
            );
            expect_offset += bytes;
        }
        assert_eq!(packed.len() as u32, expect_offset);
    }

    #[test]
    fn qmatrix_mirrors_the_resolved_pps_lists() {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let info = parser
            .parse_access_unit(Codec::H264, &clip.samples[0])
            .unwrap();
        let h264 = info.params.h264.as_ref().unwrap();
        let qm = build_h264_qmatrix(&info).unwrap();
        assert_eq!(qm.scaling_lists_4x4, h264.pps_scaling_lists_4x4);
        assert_eq!(qm.scaling_lists_8x8[0], h264.pps_scaling_lists_8x8[0]);
        assert_eq!(qm.scaling_lists_8x8[1], h264.pps_scaling_lists_8x8[1]);
    }

    #[cfg(windows)]
    #[test]
    fn decode_profile_guid_mappings() {
        use windows::Win32::Media::MediaFoundation as mf;
        assert_eq!(
            decode_profile_guid(Codec::H264, 8),
            Some(mf::D3D12_VIDEO_DECODE_PROFILE_H264)
        );
        assert_eq!(
            decode_profile_guid(Codec::Hevc, 8),
            Some(mf::D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN)
        );
        assert_eq!(
            decode_profile_guid(Codec::Hevc, 10),
            Some(mf::D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10)
        );
        assert_eq!(
            decode_profile_guid(Codec::H264, 10),
            None,
            "Phase 3 is 8-bit H.264 only"
        );
        assert_eq!(decode_profile_guid(Codec::Av1, 8), None);
        assert_eq!(
            mf::D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED.0,
            REFERENCE_ONLY_ALLOCATIONS_REQUIRED,
            "the pure gate's flag value is the pinned windows crate's"
        );
    }
}
