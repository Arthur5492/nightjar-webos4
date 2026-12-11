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
#[cfg(any(windows, test))]
use std::sync::Arc;
#[cfg(any(windows, test))]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(any(windows, test))]
use super::dpb::Dpb;
use super::dpb::{DpbError, RefFrame};
#[cfg(any(windows, test))]
use super::types::Codec;
use super::types::{
    CodecParams, HevcParams, HevcPictureInfo, HevcScalingLists, ParseError, PictureInfo, SliceKind,
};
use super::vk_decode_hevc::{HevcPocDpb, PocRef};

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
    /// The DPB returned `Exhausted`: every occupant is a protected reference
    /// (listed, MMCO-named or long-term), so allocation cannot place the current
    /// picture without replacing one — and did not mutate the DPB trying. Fatal
    /// to the session (the pipeline falls back visibly); returned before any
    /// submission, never decoded against a wrong reference surface.
    ReferenceEvicted,
    /// A HEVC/AV1 picture references a picture the session's DPB no longer
    /// holds (packet loss: the referenced access unit was dropped). Fatal to
    /// the session (the pipeline falls back visibly); nothing was submitted.
    MissingReference,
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
                "DPB allocation found no safe victim (every slot is a protected \
                 reference) (refusing to submit against a wrong reference)"
            ),
            Self::MissingReference => write!(
                f,
                "a referenced picture is missing from the DPB (the access unit \
                 carrying it was dropped)"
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

#[cfg(windows)]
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
/// `pack_h264_slices` output: the packed Annex-B bytes and each slice's
/// `(offset, length)` range inside them.
pub type PackedH264Slices = (Vec<u8>, Vec<(u32, u32)>);

pub fn pack_h264_slices(au: &[u8], info: &PictureInfo) -> Result<PackedH264Slices> {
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
            h264.pic_height_in_map_units_minus1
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
    // num_ref_frames is the SPS max_num_ref_frames (not the populated-entry count),
    // clamped to the DPB capacity the surfaces are indexed by. The reference-list
    // arrays are filled by the loop below; every other field is set here.
    let mut pp = PicParamsH264 {
        w_frame_width_in_mbs_minus1: u16::try_from(h264.pic_width_in_mbs_minus1)
            .map_err(|_| D3d12DecodeError::Overflow)?,
        w_frame_height_in_mbs_minus1: frame_height_in_mbs_minus1,
        curr_pic: h264_pic_entry(curr_slot as u32, false),
        num_ref_frames: (info.params.max_num_ref_frames as usize)
            .min(dpb_capacity)
            .min(16) as u8,
        w_bit_fields: bits,
        bit_depth_luma_minus8: info.params.bit_depth_luma.saturating_sub(8),
        bit_depth_chroma_minus8: info.params.bit_depth_chroma.saturating_sub(8),
        // Reserved16Bits = 3 signals that the Qmatrix scaling lists are present, in
        // the spec's zigzag order (the order the parser stores them in).
        reserved16_bits: 3,
        status_report_feedback_number: feedback,
        curr_field_order_cnt: [info.poc, info.poc + info.delta_poc_bottom],
        pic_init_qs_minus26: h264.pic_init_qs_minus26,
        chroma_qp_index_offset: h264.chroma_qp_index_offset,
        second_chroma_qp_index_offset: h264.second_chroma_qp_index_offset,
        // ContinuationFlag must be set, or the driver ignores every field after it.
        continuation_flag: 1,
        pic_init_qp_minus26: h264.pic_init_qp_minus26,
        num_ref_idx_l0_active_minus1: info.num_ref_idx_l0_active.saturating_sub(1),
        num_ref_idx_l1_active_minus1: info.num_ref_idx_l1_active.saturating_sub(1),
        frame_num: u16::try_from(info.frame_num).map_err(|_| D3d12DecodeError::Overflow)?,
        log2_max_frame_num_minus4: h264.log2_max_frame_num_minus4,
        pic_order_cnt_type: h264.pic_order_cnt_type,
        log2_max_pic_order_cnt_lsb_minus4: h264.log2_max_pic_order_cnt_lsb_minus4,
        delta_pic_order_always_zero_flag: u8::from(h264.delta_pic_order_always_zero_flag),
        direct_8x8_inference_flag: u8::from(h264.direct_8x8_inference_flag),
        entropy_coding_mode_flag: u8::from(h264.entropy_coding_mode_flag),
        pic_order_present_flag: u8::from(h264.bottom_field_pic_order_in_frame_present_flag),
        deblocking_filter_control_present_flag: u8::from(
            h264.deblocking_filter_control_present_flag,
        ),
        redundant_pic_cnt_present_flag: u8::from(h264.redundant_pic_cnt_present_flag),
        ..Default::default()
    };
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

/// One `DXVA_PicEntry_HEVC`: bits 0..6 the surface/slot index, bit 7 the associated
/// flag (long-term reference entries; always 0 for `CurrPic`). Unused `RefPicList`
/// entries are the DXVA sentinel `0xFF` — index 127 with the associated bit set.
pub fn hevc_pic_entry(index: u32, associated: bool) -> Result<u8> {
    if index > 0x7E {
        return Err(D3d12DecodeError::BadParams(
            "HEVC DPB slot index exceeds the DXVA PicEntry 7-bit index (max 0x7E; \
             0x7F/0xFF are the sentinel encodings)",
        ));
    }
    Ok(((index as u8) & 0x7F) | u8::from(associated) << 7)
}

/// `DXVA_PicParams_HEVC` (SDK `dxva.h` lines 1177-1279, packed-1, 232 bytes). Local
/// mirror: the pinned windows crate carries no DXVA picture-parameter types. The three
/// bitfield unions are kept as their raw words (`wFormatAndSequenceInfoFlags`,
/// `dwCodingParamToolFlags`, `dwCodingSettingPicturePropertyFlags`); bit positions are
/// built in [`build_hevc_pic_params`] exactly as the header declares them.
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
pub struct PicParamsHevc {
    pub pic_width_in_min_cbs_y: u16,
    pub pic_height_in_min_cbs_y: u16,
    pub w_format_and_sequence_info_flags: u16,
    pub curr_pic: u8,
    pub sps_max_dec_pic_buffering_minus1: u8,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub uc_num_delta_pocs_of_ref_rps_idx: u8,
    pub w_num_bits_for_short_term_rps_in_slice: u16,
    pub reserved_bits2: u16,
    pub dw_coding_param_tool_flags: u32,
    pub dw_coding_setting_picture_property_flags: u32,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    pub diff_cu_qp_delta_depth: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub log2_parallel_merge_level_minus2: u8,
    pub curr_pic_order_cnt_val: i32,
    pub ref_pic_list: [u8; 15],
    pub reserved_bits5: u8,
    pub pic_order_cnt_val_list: [i32; 15],
    pub ref_pic_set_st_curr_before: [u8; 8],
    pub ref_pic_set_st_curr_after: [u8; 8],
    pub ref_pic_set_lt_curr: [u8; 8],
    pub reserved_bits6: u16,
    pub reserved_bits7: u16,
    pub status_report_feedback_number: u32,
}

impl Default for PicParamsHevc {
    fn default() -> Self {
        // SAFETY: all-zero is the DXVA default for every field of this packed struct.
        unsafe { std::mem::zeroed() }
    }
}

/// `DXVA_Qmatrix_HEVC` (SDK `dxva.h` lines 1315-1325, packed-1, 1000 bytes): the
/// resolved HEVC scaling lists in the spec's diagonal scan order (the order the
/// parser stores and the bitstream codes them), the two 32x32 lists DXVA carries
/// (matrices 0 and 3), and the DC coefficients (`scaling_list_dc_coef_minus8 + 8`).
#[repr(C, packed(1))]
#[derive(Clone, Copy)]
pub struct QmatrixHevc {
    pub uc_scaling_lists0: [[u8; 16]; 6],
    pub uc_scaling_lists1: [[u8; 64]; 6],
    pub uc_scaling_lists2: [[u8; 64]; 6],
    pub uc_scaling_lists3: [[u8; 64]; 2],
    pub uc_scaling_list_dc_coef_size_id2: [u8; 6],
    pub uc_scaling_list_dc_coef_size_id3: [u8; 2],
}

impl Default for QmatrixHevc {
    fn default() -> Self {
        // SAFETY: all-zero is the DXVA "no lists" encoding.
        unsafe { std::mem::zeroed() }
    }
}

/// `DXVA_Slice_HEVC_Short` (SDK `dxva.h` lines 1327-1332, packed-1, 10 bytes): where
/// one slice segment's Annex-B bytes sit in the bitstream buffer. The driver parses
/// the slice segment header from those bytes; DXVA's short form carries no per-slice
/// header fields of its own.
#[repr(C, packed(1))]
#[derive(Clone, Copy, Default)]
pub struct SliceHevcShort {
    pub bs_nal_unit_data_location: u32,
    pub slice_bytes_in_buffer: u32,
    pub w_bad_slice_chopping: u16,
}

/// `pack_hevc_slices` output: the packed Annex-B bytes and each slice segment's
/// `(offset, length)` range inside them.
pub type PackedHevcSlices = (Vec<u8>, Vec<(u32, u32)>);

/// Appends one access unit's slice segments to a fresh buffer as Annex-B NAL units
/// (fresh 3-byte start codes, emulation-prevention bytes inside the copied ranges
/// preserved — the DXVA2 `dxva2_hevc.c` packing) and returns each slice's
/// `(offset, length)` in that buffer, the start code included.
pub fn pack_hevc_slices(au: &[u8], info: &HevcPictureInfo) -> Result<PackedHevcSlices> {
    let mut packed = Vec::new();
    let mut ranges = Vec::with_capacity(info.slices.len());
    for slice in &info.slices {
        let nal = au
            .get(slice.nal_range.clone())
            .ok_or(D3d12DecodeError::Overflow)?;
        let start = u32::try_from(packed.len()).map_err(|_| D3d12DecodeError::Overflow)?;
        packed.extend_from_slice(&[0, 0, 1]);
        packed.extend_from_slice(nal);
        let len = u32::try_from(3 + nal.len()).map_err(|_| D3d12DecodeError::Overflow)?;
        ranges.push((start, len));
    }
    Ok((packed, ranges))
}

/// Builds the `DXVA_Slice_HEVC_Short` array for [`pack_hevc_slices`] output.
/// `wBadSliceChopping` stays 0: Phase-1 slice ranges are whole NAL units, never chopped.
pub fn build_hevc_slice_control(ranges: &[(u32, u32)]) -> Vec<SliceHevcShort> {
    ranges
        .iter()
        .map(|&(offset, len)| SliceHevcShort {
            bs_nal_unit_data_location: offset,
            slice_bytes_in_buffer: len,
            w_bad_slice_chopping: 0,
        })
        .collect()
}

/// Whether the HEVC decode arguments carry a `DXVA_Qmatrix_HEVC`: the SDK's D3D12VA path
/// passes the inverse-quantization matrix only when the SPS enables scaling lists
/// (`dwCodingParamToolFlags & 1`). Pure.
pub fn hevc_uses_qmatrix(params: &HevcParams) -> bool {
    params.scaling_list_enabled_flag
}

/// The SPS `sps_max_dec_pic_buffering_minus1` the highest sub-layer signals: HEVC
/// applies the highest signalled value to every lower sub-layer, which is what the
/// DXVA field carries (FFmpeg's `sps->temporal_layer[sps->max_sub_layers - 1]`).
/// Pure.
fn hevc_max_dec_pic_buffering_minus1(params: &HevcParams) -> u8 {
    params.max_dec_pic_buffering_minus1[usize::from(params.max_sub_layers_minus1.min(6))]
}

/// Pure `DXVA_PicParams_HEVC` builder: `info` is Phase 1's picture, `refs` its resolved
/// used-by-current references in signalled order (short-term negatives, short-term
/// positives, long-term — `HevcPocDpb::resolve`), `curr_slot` the DPB slot this picture
/// decodes into, `dpb_capacity` the pool the `CurrPic`/`RefPicList` surface indices
/// address, and `feedback` the status-report counter.
///
/// The RPS arrays carry *indices into `RefPicList`* (not surface indices), exactly as
/// the SDK defines them: `RefPicList` entries carry the surface slot and the long-term
/// associated flag, and `PicOrderCntValList` the matching POCs. Fields Phase 1 cannot
/// express refuse instead of guessing: a short-term RPS signalled in the slice header
/// needs `wNumBitsForShortTermRPSInSlice`/`ucNumDeltaPocsOfRefRpsIdx` (the parser keeps
/// no RPS bit length), so those pictures are refused before any submission.
pub fn build_hevc_pic_params(
    info: &HevcPictureInfo,
    refs: &[PocRef],
    curr_slot: usize,
    dpb_capacity: usize,
    feedback: u32,
) -> Result<PicParamsHevc> {
    let params = &info.params;
    // A short-term RPS *inside the slice header* needs the RPS bit length and the
    // referenced set's delta-POC count; `HevcPictureInfo` mirrors neither (cros keeps
    // `st_rps_bits`/`rps_idx_num_delta_pocs` privately), so the driver could not find
    // the end of the RPS to parse the rest of the slice header. IDR pictures carry no
    // RPS at all (the flag reads false with nothing signalled).
    if !info.is_idr && !info.short_term_ref_pic_set_sps_flag {
        return Err(D3d12DecodeError::BadParams(
            "HEVC short-term RPS signalled in the slice header is not supported: \
             HevcPictureInfo exposes no RPS bit length (DXVA \
             wNumBitsForShortTermRPSInSlice) or referenced-set delta count",
        ));
    }
    let set = &info.short_term_ref_pic_set;
    let before = set.used_by_curr_pic_s0.iter().filter(|&&used| used).count();
    let after = set.used_by_curr_pic_s1.iter().filter(|&&used| used).count();
    let long_term = info
        .used_by_curr_pic_lt
        .iter()
        .filter(|&&used| used)
        .count();
    if before > 8 || after > 8 || long_term > 8 || before + after + long_term > 15 {
        return Err(D3d12DecodeError::BadParams(
            "HEVC RPS exceeds the DXVA RefPicSet arrays (8 per side, 15 references)",
        ));
    }
    if curr_slot >= dpb_capacity {
        return Err(D3d12DecodeError::BadParams(
            "HEVC current slot outside the DPB capacity cannot be the DXVA CurrPic",
        ));
    }
    if refs.len() != before + after + long_term {
        return Err(D3d12DecodeError::BadParams(
            "HEVC resolved references do not match the picture's RPS used-by-current set",
        ));
    }
    if refs.iter().any(|reference| reference.slot >= dpb_capacity) {
        return Err(D3d12DecodeError::BadParams(
            "reference slot outside the DPB capacity cannot be indexed in DXVA_PicParams_HEVC",
        ));
    }
    if dpb_capacity == 0 || dpb_capacity > 16 {
        return Err(D3d12DecodeError::BadParams(
            "HEVC DPB capacity outside the DXVA/Main-profile 1..=16 slot range",
        ));
    }
    if info.colour_plane_id != 0 {
        return Err(D3d12DecodeError::BadParams(
            "HEVC colour_plane_id pictures (separate colour planes) are not supported",
        ));
    }
    if let Some(vui) = params.vui.as_ref()
        && vui.field_seq_flag
    {
        return Err(D3d12DecodeError::BadParams(
            "HEVC field_seq_flag (field-coded) streams are not supported: DXVA decodes \
             frame pictures only",
        ));
    }
    let min_cb_shift = params
        .log2_min_luma_coding_block_size_minus3
        .checked_add(3)
        .filter(|shift| *shift < 32)
        .ok_or(D3d12DecodeError::Overflow)?;
    let min_cb = 1u32 << min_cb_shift;
    let pic_width_in_min_cbs_y = u16::try_from(info.params.coded_width.div_ceil(min_cb))
        .map_err(|_| D3d12DecodeError::Overflow)?;
    let pic_height_in_min_cbs_y = u16::try_from(info.params.coded_height.div_ceil(min_cb))
        .map_err(|_| D3d12DecodeError::Overflow)?;
    let format_flags = ((u32::from(params.chroma_format_idc) & 0b11)
        | u32::from(params.separate_colour_plane_flag) << 2
        | (u32::from(params.bit_depth_luma_minus8) & 0b111) << 3
        | (u32::from(params.bit_depth_chroma_minus8) & 0b111) << 6
        | (u32::from(params.log2_max_pic_order_cnt_lsb_minus4) & 0b1111) << 9)
        as u16;
    let mut tools: u32 = 0;
    fn set_bit(bits: &mut u32, bit: u32, value: bool) {
        if value {
            *bits |= 1 << bit;
        }
    }
    set_bit(&mut tools, 0, params.scaling_list_enabled_flag);
    set_bit(&mut tools, 1, params.amp_enabled_flag);
    set_bit(&mut tools, 2, params.sample_adaptive_offset_enabled_flag);
    set_bit(&mut tools, 3, params.pcm_enabled_flag);
    if params.pcm_enabled_flag {
        tools |= (u32::from(params.pcm_sample_bit_depth_luma_minus1) & 0xF) << 4;
        tools |= (u32::from(params.pcm_sample_bit_depth_chroma_minus1) & 0xF) << 8;
        tools |= (u32::from(params.log2_min_pcm_luma_coding_block_size_minus3) & 0b11) << 12;
        tools |= (u32::from(params.log2_diff_max_min_pcm_luma_coding_block_size) & 0b11) << 14;
    }
    set_bit(&mut tools, 16, params.pcm_loop_filter_disabled_flag);
    set_bit(&mut tools, 17, params.long_term_ref_pics_present_flag);
    set_bit(&mut tools, 18, params.temporal_mvp_enabled_flag);
    set_bit(&mut tools, 19, params.strong_intra_smoothing_enabled_flag);
    set_bit(&mut tools, 20, params.dependent_slice_segments_enabled_flag);
    set_bit(&mut tools, 21, params.output_flag_present_flag);
    tools |= (u32::from(params.num_extra_slice_header_bits) & 0b111) << 22;
    set_bit(&mut tools, 25, params.sign_data_hiding_enabled_flag);
    set_bit(&mut tools, 26, params.cabac_init_present_flag);
    let mut picture_flags: u32 = 0;
    set_bit(&mut picture_flags, 0, params.constrained_intra_pred_flag);
    set_bit(&mut picture_flags, 1, params.transform_skip_enabled_flag);
    set_bit(&mut picture_flags, 2, params.cu_qp_delta_enabled_flag);
    set_bit(
        &mut picture_flags,
        3,
        params.slice_chroma_qp_offsets_present_flag,
    );
    set_bit(&mut picture_flags, 4, params.weighted_pred_flag);
    set_bit(&mut picture_flags, 5, params.weighted_bipred_flag);
    set_bit(&mut picture_flags, 6, params.transquant_bypass_enabled_flag);
    set_bit(&mut picture_flags, 7, params.tiles_enabled_flag);
    set_bit(
        &mut picture_flags,
        8,
        params.entropy_coding_sync_enabled_flag,
    );
    set_bit(&mut picture_flags, 9, params.uniform_spacing_flag);
    set_bit(
        &mut picture_flags,
        10,
        params.tiles_enabled_flag && params.loop_filter_across_tiles_enabled_flag,
    );
    set_bit(
        &mut picture_flags,
        11,
        params.loop_filter_across_slices_enabled_flag,
    );
    set_bit(
        &mut picture_flags,
        12,
        params.deblocking_filter_override_enabled_flag,
    );
    set_bit(
        &mut picture_flags,
        13,
        params.deblocking_filter_disabled_flag,
    );
    set_bit(
        &mut picture_flags,
        14,
        params.lists_modification_present_flag,
    );
    set_bit(
        &mut picture_flags,
        15,
        params.slice_segment_header_extension_present_flag,
    );
    set_bit(&mut picture_flags, 16, info.is_irap); // IrapPicFlag
    set_bit(&mut picture_flags, 17, info.is_idr); // IdrPicFlag
    set_bit(&mut picture_flags, 18, info.is_irap); // IntraPicFlag (the FFmpeg mapping)
    let mut column_widths = [0u16; 19];
    let mut row_heights = [0u16; 21];
    let mut num_tile_columns_minus1 = 0;
    let mut num_tile_rows_minus1 = 0;
    if params.tiles_enabled_flag {
        let columns = usize::from(params.num_tile_columns_minus1) + 1;
        let rows = usize::from(params.num_tile_rows_minus1) + 1;
        if columns > 20 || rows > 22 {
            return Err(D3d12DecodeError::BadParams(
                "HEVC tile grid exceeds the DXVA column/row width arrays",
            ));
        }
        num_tile_columns_minus1 = params.num_tile_columns_minus1;
        num_tile_rows_minus1 = params.num_tile_rows_minus1;
        if !params.uniform_spacing_flag {
            let wanted_columns = columns - 1;
            let wanted_rows = rows - 1;
            if params.column_width_minus1.len() < wanted_columns
                || params.row_height_minus1.len() < wanted_rows
            {
                return Err(D3d12DecodeError::BadParams(
                    "HEVC non-uniform tile grid is missing its column/row extents",
                ));
            }
            for (slot, &value) in column_widths
                .iter_mut()
                .zip(params.column_width_minus1.iter())
            {
                *slot = u16::try_from(value).map_err(|_| D3d12DecodeError::Overflow)?;
            }
            for (slot, &value) in row_heights.iter_mut().zip(params.row_height_minus1.iter()) {
                *slot = u16::try_from(value).map_err(|_| D3d12DecodeError::Overflow)?;
            }
        }
    }
    let mut ref_pic_list = [0xFFu8; 15];
    let mut pic_order_cnt_val_list = [0i32; 15];
    for (entry, reference) in refs.iter().enumerate() {
        ref_pic_list[entry] = hevc_pic_entry(reference.slot as u32, reference.long_term)?;
        pic_order_cnt_val_list[entry] = reference.poc;
    }
    let rps_index = |start: usize, count: usize| -> [u8; 8] {
        let mut entries = [0xFFu8; 8];
        for (offset, slot) in entries.iter_mut().take(count).enumerate() {
            *slot = (start + offset) as u8;
        }
        entries
    };
    let ref_pic_set_st_curr_before = rps_index(0, before);
    let ref_pic_set_st_curr_after = rps_index(before, after);
    let ref_pic_set_lt_curr = rps_index(before + after, long_term);
    Ok(PicParamsHevc {
        pic_width_in_min_cbs_y,
        pic_height_in_min_cbs_y,
        w_format_and_sequence_info_flags: format_flags,
        curr_pic: hevc_pic_entry(curr_slot as u32, false)?,
        sps_max_dec_pic_buffering_minus1: hevc_max_dec_pic_buffering_minus1(params),
        log2_min_luma_coding_block_size_minus3: params.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: params.log2_diff_max_min_luma_coding_block_size,
        log2_min_transform_block_size_minus2: params.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_transform_block_size: params.log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: params.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: params.max_transform_hierarchy_depth_intra,
        num_short_term_ref_pic_sets: params.num_short_term_ref_pic_sets,
        num_long_term_ref_pics_sps: params.num_long_term_ref_pics_sps,
        num_ref_idx_l0_default_active_minus1: params.num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1: params.num_ref_idx_l1_default_active_minus1,
        init_qp_minus26: params.init_qp_minus26,
        uc_num_delta_pocs_of_ref_rps_idx: 0,
        w_num_bits_for_short_term_rps_in_slice: 0,
        reserved_bits2: 0,
        dw_coding_param_tool_flags: tools,
        dw_coding_setting_picture_property_flags: picture_flags,
        pps_cb_qp_offset: params.cb_qp_offset,
        pps_cr_qp_offset: params.cr_qp_offset,
        num_tile_columns_minus1,
        num_tile_rows_minus1,
        column_width_minus1: column_widths,
        row_height_minus1: row_heights,
        diff_cu_qp_delta_depth: params.diff_cu_qp_delta_depth,
        pps_beta_offset_div2: params.beta_offset_div2,
        pps_tc_offset_div2: params.tc_offset_div2,
        log2_parallel_merge_level_minus2: params.log2_parallel_merge_level_minus2,
        curr_pic_order_cnt_val: info.poc,
        ref_pic_list,
        reserved_bits5: 0,
        pic_order_cnt_val_list,
        ref_pic_set_st_curr_before,
        ref_pic_set_st_curr_after,
        ref_pic_set_lt_curr,
        reserved_bits6: 0,
        reserved_bits7: 0,
        status_report_feedback_number: feedback,
    })
}

/// HEVC Table 7-5 default 4x4 scaling list.
const HEVC_DEFAULT_SCALING_LIST_4X4: [u8; 16] = [16; 16];
/// HEVC Table 7-6 default scaling list, intra matrices (`matrixId` 0..2).
const HEVC_DEFAULT_SCALING_LIST_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20,
    21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31,
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];
/// HEVC Table 7-6 default scaling list, inter matrices (`matrixId` 3..5).
const HEVC_DEFAULT_SCALING_LIST_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20,
    20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28,
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

/// The spec's default scaling lists, active when the SPS enables scaling lists but
/// neither the SPS nor the PPS carries `scaling_list_data( )` (HEVC §7.4.5: an absent
/// structure is the Table 7-5/7-6 default, never a zero list). The parser's
/// `ScalingLists::default()` is all-zero (cros fills defaults only per signalled
/// matrix), so the builder must supply these itself.
fn hevc_default_scaling_lists() -> HevcScalingLists {
    let mut lists = HevcScalingLists::default();
    lists.scaling_list_4x4 = [HEVC_DEFAULT_SCALING_LIST_4X4; 6];
    for matrix in 0..6 {
        let table = if matrix < 3 {
            HEVC_DEFAULT_SCALING_LIST_INTRA
        } else {
            HEVC_DEFAULT_SCALING_LIST_INTER
        };
        lists.scaling_list_8x8[matrix] = table;
        lists.scaling_list_16x16[matrix] = table;
        lists.scaling_list_32x32[matrix] = table;
    }
    // Every default list's inferred DC coefficient is 16 (`- 8` = 8).
    lists.scaling_list_dc_coef_minus8_16x16 = [8; 6];
    lists.scaling_list_dc_coef_minus8_32x32 = [8; 6];
    lists
}

/// Pure `DXVA_Qmatrix_HEVC` builder from the active scaling lists (PPS lists when the
/// PPS signals them, else the SPS lists, else the spec's default lists when neither
/// structure is present — an absent set means the SPS lists, matching FFmpeg). The
/// parser stores lists in the spec's diagonal order, which is the order DXVA wants;
/// the DC coefficients convert from `scaling_list_dc_coef_minus8`.
pub fn build_hevc_qmatrix(params: &HevcParams) -> Result<QmatrixHevc> {
    let default_lists;
    let lists = if params.pps_scaling_list_data_present_flag {
        &params.pps_scaling_lists
    } else if params.scaling_list_data_present_flag {
        &params.scaling_lists
    } else {
        default_lists = hevc_default_scaling_lists();
        &default_lists
    };
    let mut dc_size_id2 = [0u8; 6];
    let mut dc_size_id3 = [0u8; 2];
    for (entry, &dc) in dc_size_id2
        .iter_mut()
        .zip(lists.scaling_list_dc_coef_minus8_16x16.iter())
    {
        *entry = u8::try_from(i32::from(dc) + 8).map_err(|_| D3d12DecodeError::Overflow)?;
    }
    // DXVA carries the two 32x32 matrices 0 and 3 only; the other four cannot be
    // expressed by this struct (as with the 8x8 slots' documented H.264 gap).
    for (entry, &dc) in dc_size_id3.iter_mut().zip(
        [
            lists.scaling_list_dc_coef_minus8_32x32[0],
            lists.scaling_list_dc_coef_minus8_32x32[3],
        ]
        .iter(),
    ) {
        *entry = u8::try_from(i32::from(dc) + 8).map_err(|_| D3d12DecodeError::Overflow)?;
    }
    Ok(QmatrixHevc {
        uc_scaling_lists0: lists.scaling_list_4x4,
        uc_scaling_lists1: lists.scaling_list_8x8,
        uc_scaling_lists2: lists.scaling_list_16x16,
        uc_scaling_lists3: [lists.scaling_list_32x32[0], lists.scaling_list_32x32[3]],
        uc_scaling_list_dc_coef_size_id2: dc_size_id2,
        uc_scaling_list_dc_coef_size_id3: dc_size_id3,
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
#[cfg(any(windows, test))]
const REFERENCE_ONLY_ALLOCATIONS_REQUIRED: i32 = 4;

/// Whether a probed configuration must be refused at open: decode tier below 2
/// (tier 1 lacks the motion-vector/reference semantics this session submits), or
/// reference-only allocations required (this session allocates output surfaces in
/// the decoder heap). Capturing the probe without gating it would silently decode
/// on a configuration the driver did not offer. Pure (`tier`/`flags` are the raw
/// probe values).
#[cfg(any(windows, test))]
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
#[cfg(any(windows, test))]
fn poisoned_blocks(poisoned: bool, is_idr: bool) -> bool {
    poisoned && !is_idr
}

/// The session parameters every open checks first: H.264, 8-bit 4:2:0, frame pictures only
/// (field-picture POC/ref semantics are not mirrored for DXVA here), the SPS/PPS ids, the coded
/// extent the pools are made at, and the frame-number width the DPB is sized with.
#[cfg(windows)]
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
#[cfg(any(windows, test))]
struct SubmittedFence(Option<u64>);

#[cfg(any(windows, test))]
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
#[cfg(any(windows, test))]
fn transient_output_count(dpb_slots: usize) -> usize {
    dpb_slots + 2
}

/// First unleased transient-ring entry at or after `next` (lease counters live beside the
/// DPB resources in `counters[base..base + count]`), or `None` when every transient is
/// leased — the `PipelineFull` decision, made before any DPB state is touched. Pure
/// apart from the counters themselves.
#[cfg(any(windows, test))]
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
/// Inserts `info` through the DPB's protected allocation, mapping its
/// no-safe-victim outcome to this session's fatal reference-eviction refusal:
/// `Dpb::apply_picture` protects every slot in `info`'s spec default lists,
/// every long-term slot and every MMCO-named slot, evicts transient-first, and
/// returns `DpbError::Exhausted` without mutating the DPB when no safe victim
/// exists. Exhausted surfaces as [`D3d12DecodeError::ReferenceEvicted`] (fatal:
/// the pipeline falls back visibly, and nothing is submitted); any other DPB
/// error keeps its `Dpb` variant. Pure bookkeeping, no GPU work.
#[cfg(any(windows, test))]
fn apply_picture_guarded(dpb: &mut Dpb, info: &PictureInfo) -> Result<usize> {
    dpb.apply_picture(info).map_err(|error| {
        if error == DpbError::Exhausted {
            D3d12DecodeError::ReferenceEvicted
        } else {
            D3d12DecodeError::from(error)
        }
    })
}

/// Every post-allocation DPB reference for the submitted `RefFrameList`
/// (L0-then-L1 order, deduplicated, current slot excluded): the DXVA combined
/// list must carry every short- and long-term reference, since a slice-header
/// modification may select any of them — more than `info`'s signalled active
/// counts. `Dpb::default_ref_lists_for` truncates to those counts, so this asks
/// for the pool bound instead: a copy of `info` with both active counts raised
/// to the DPB capacity (and I/SI read through the P path, whose list 0 is the
/// full reference set), never legacy-shim fake counts. For B pictures the
/// result keeps the spec list-0 order (past descending POC, future ascending,
/// long-term ascending). Pure.
#[cfg(any(windows, test))]
fn all_refs_after_insert(dpb: &Dpb, info: &PictureInfo, current_slot: usize) -> Vec<RefFrame> {
    let mut full = info.clone();
    let active = u8::try_from(dpb.capacity()).unwrap_or(u8::MAX);
    full.num_ref_idx_l0_active = active;
    full.num_ref_idx_l1_active = active;
    if matches!(full.slice_type, SliceKind::I | SliceKind::Si) {
        full.slice_type = SliceKind::P;
    }
    let lists = dpb.default_ref_lists_for(&full);
    let mut refs: Vec<RefFrame> = Vec::new();
    for reference in lists.l0.iter().chain(lists.l1.iter()) {
        if reference.slot != current_slot && !refs.iter().any(|seen| seen.slot == reference.slot) {
            refs.push(*reference);
        }
    }
    refs
}

/// The `ReferenceFrames` texture array is indexed by DPB slot: entry `i` is slot
/// `i`'s resource and `NumTexture2Ds` is the DPB capacity, because the DXVA
/// `CurrPic`/`RefFrameList` indices the driver dereferences are slot numbers
/// (including the current picture at its own slot). Pure.
#[cfg(any(windows, test))]
fn reference_texture_slots(capacity: usize) -> Vec<usize> {
    (0..capacity).collect()
}

/// The presenter-fence value a transient reuse must wait: the last value allocated
/// to that transient (`next_value - 1`), and only when the presenter actually
/// copied (signalled) that lease — a lease dropped from the picture queue without
/// a presenter copy leaves nothing reading the transient, so reuse waits nothing.
/// Pure.
#[cfg(any(windows, test))]
fn presenter_copy_wait_target(copied: bool, next_value: u64) -> Option<u64> {
    copied
        .then(|| next_value.saturating_sub(1))
        .filter(|value| *value > 0)
}

/// Bitstream upload-buffer capacity; one access unit's packed slices must fit.
#[cfg(windows)]
const BITSTREAM_CAPACITY: u64 = 16 << 20;
/// Bounded fence wait for [`Session::wait`] (mirrors `vk_decode`'s gate).
#[cfg(any(windows, test))]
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
    use windows::core::{IUnknown, Interface};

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

    /// The codec-specific state one open session carries: the H.264 DPB (plus the
    /// bottom-field POC map `RefFrame` lacks), the HEVC POC DPB, and the open-time
    /// parameter-set identity. A session opens for exactly one codec; a decode call of
    /// another shape refuses instead of dispatching into the wrong DPB.
    enum SessionState {
        H264 {
            /// Open-time sizing identity; any later mismatch is refused (see
            /// [`SessionSizing`]).
            sizing: SessionSizing,
            dpb: Dpb,
            /// Per-slot bottom-field POC recorded at `apply_picture` time (`RefFrame`
            /// carries only the top POC; `dpb.rs` is owned elsewhere, so the map lives
            /// here, indexed by slot and overwritten on slot reuse).
            bottom_poc_by_slot: Vec<Option<i32>>,
            /// Set by a `PipelineFull` drop (the dropped AU may be a reference the
            /// DPB never saw); cleared by the next IDR. See [`poisoned_blocks`].
            poisoned: bool,
        },
        Hevc {
            /// Open-time parameter sets; a same-id redefinition is refused.
            params: HevcParams,
            dpb: HevcPocDpb,
            /// See the H.264 variant: dropped references poison the session until an
            /// IDR clears the DPB.
            poisoned: bool,
        },
    }

    impl SessionState {
        /// DPB slot count the pool's surface indices address.
        fn capacity(&self) -> usize {
            match self {
                Self::H264 { dpb, .. } => dpb.capacity(),
                Self::Hevc { dpb, .. } => dpb.capacity(),
            }
        }

        /// Whether a dropped access unit poisoned the session (see
        /// [`poisoned_blocks`]).
        fn poisoned(&self) -> bool {
            match self {
                Self::H264 { poisoned, .. } | Self::Hevc { poisoned, .. } => *poisoned,
            }
        }

        fn set_poisoned(&mut self, value: bool) {
            match self {
                Self::H264 { poisoned, .. } | Self::Hevc { poisoned, .. } => *poisoned = value,
            }
        }
    }

    /// One codec's picture-parameter argument. Boxed so the enum is pointer-sized in
    /// [`PreparedPicture`] and the argument's address stays put while `DecodeFrame`
    /// records it.
    enum PicParamsArg {
        H264(PicParamsH264),
        Hevc(PicParamsHevc),
    }

    impl PicParamsArg {
        /// The raw argument pointer and its `D3D12_VIDEO_DECODE_FRAME_ARGUMENT.Size`.
        fn as_argument(&mut self) -> (*mut std::ffi::c_void, u32) {
            match self {
                Self::H264(params) => (
                    ptr::addr_of_mut!(*params).cast(),
                    std::mem::size_of::<PicParamsH264>() as u32,
                ),
                Self::Hevc(params) => (
                    ptr::addr_of_mut!(*params).cast(),
                    std::mem::size_of::<PicParamsHevc>() as u32,
                ),
            }
        }
    }

    /// The optional inverse-quantization-matrix argument (H.264 always carries one;
    /// HEVC only when the SPS enables scaling lists), as its raw bytes stay typed.
    enum AuxArg {
        H264(QmatrixH264),
        Hevc(QmatrixHevc),
    }

    impl AuxArg {
        fn as_argument(&mut self) -> (*mut std::ffi::c_void, u32) {
            match self {
                Self::H264(qmatrix) => (
                    ptr::addr_of_mut!(*qmatrix).cast(),
                    std::mem::size_of::<QmatrixH264>() as u32,
                ),
                Self::Hevc(qmatrix) => (
                    ptr::addr_of_mut!(*qmatrix).cast(),
                    std::mem::size_of::<QmatrixHevc>() as u32,
                ),
            }
        }
    }

    /// The slice-control argument: H.264/HEVC short slice arrays (one entry per NAL).
    enum ControlArg {
        H264(Vec<SliceH264Short>),
        Hevc(Vec<SliceHevcShort>),
    }

    impl ControlArg {
        fn as_argument(&mut self) -> (*mut std::ffi::c_void, u32) {
            match self {
                Self::H264(entries) => (
                    entries.as_mut_ptr().cast(),
                    (entries.len() * std::mem::size_of::<SliceH264Short>()) as u32,
                ),
                Self::Hevc(entries) => (
                    entries.as_mut_ptr().cast(),
                    (entries.len() * std::mem::size_of::<SliceHevcShort>()) as u32,
                ),
            }
        }
    }

    /// One prepared picture waiting for the shared submit tail: bitstream bytes and
    /// frame arguments (alive until the decode fence is waited inside
    /// [`Session::submit_prepared`]), the DPB slot it decodes into, the reference slots
    /// its decode reads, the transient it is copied to, and whether it is presented.
    struct PreparedPicture {
        packed: Vec<u8>,
        pic_params: Box<PicParamsArg>,
        aux: Option<Box<AuxArg>>,
        control: Box<ControlArg>,
        output_index: usize,
        reference_slots: Vec<usize>,
        transient_index: usize,
        present: bool,
    }

    /// A live D3D12VA session (H.264 or HEVC): device + video device, video-decode queue
    /// (plus the direct queue the DPB-to-transient copy runs on), decoder + decoder heap
    /// (DPB), slot/transient resource pools, one upload bitstream buffer and one fence
    /// signalled per submit. Not thread-safe; one session per stream, in-order submits.
    /// Creating the session touches the GPU driver (device/decoder creation); decoding
    /// through it is the ignored-test path only in this wave.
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
        /// Codec-specific DPB + open-time parameter identity (see [`SessionState`]).
        state: SessionState,
        /// DPB slot resources first (`state.capacity()`), then the transient ring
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
            let dpb = Dpb::new(max_refs, 1u32 << (log2_frame_num + 4));
            let capacity = dpb.capacity();
            let state = SessionState::H264 {
                sizing,
                dpb,
                bottom_poc_by_slot: vec![None; capacity],
                poisoned: false,
            };
            let format = if params.bit_depth_luma > 8 {
                DXGI_FORMAT_P010
            } else {
                DXGI_FORMAT_NV12
            };
            let profile = decode_profile_guid(params.codec, params.bit_depth_luma).ok_or(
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
                        MaxDecodePictureBufferCount: capacity as u32,
                    })
                },
                "CreateVideoDecoderHeap",
            )?;
            // Resource pools: DPB slots first (created in VIDEO_DECODE_WRITE, the output
            // state `DecodeFrame` writes), then the transient ring (created in COMMON,
            // moved to COPY_DEST only around its copy-in). Heap-flag SHARED on both so
            // leases can export NT handles for the presenter.
            let transient_count = transient_output_count(capacity);
            let count = capacity + transient_count;
            let mut resources = Vec::with_capacity(count);
            for _ in 0..capacity {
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
            let mut states = vec![ResourceState::DecodeWrite; capacity];
            states.resize(count, ResourceState::Common);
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
                state,
                transient_count,
                next_transient: 0,
                bitstream,
                bitstream_mapped: mapped.cast::<u8>(),
                format,
                retired: Vec::new(),
            })
        }

        fn pick_transient(&self) -> Option<usize> {
            pick_transient_from(
                &self.counters,
                self.state.capacity(),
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
        /// in the DPB through the DPB's protected allocation (spec default lists,
        /// MMCO-named and long-term slots protected; `Exhausted` surfaces as
        /// [`D3d12DecodeError::ReferenceEvicted`] before any submit); the submitted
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
            let SessionState::H264 { sizing, .. } = &self.state else {
                return Err(D3d12DecodeError::BadParams(
                    "H.264 picture submitted to a non-H.264 session",
                ));
            };
            sizing.check(&info.params)?;
            if poisoned_blocks(self.state.poisoned(), info.is_idr) {
                return Err(D3d12DecodeError::Poisoned);
            }
            if info.is_idr {
                // An IDR clears the DPB in `apply_picture`; a PipelineFull below
                // re-poisons before anything is marked.
                self.state.set_poisoned(false);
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
                    self.state.set_poisoned(true);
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
            // The DPB's protected allocation places the picture itself: every
            // slot in the spec lists `default_ref_lists_for(info)` computes, every
            // long-term slot and every MMCO-named slot is protected, eviction is
            // transient-first, and `Exhausted` (no safe victim) surfaces here as
            // the fatal `ReferenceEvicted` — before the bottom-POC map below or
            // any GPU submit, with the DPB unmutated. The pipeline falls back
            // visibly; never a submit against a wrong reference.
            let slot_index = {
                let SessionState::H264 {
                    dpb,
                    bottom_poc_by_slot,
                    ..
                } = &mut self.state
                else {
                    unreachable!("state matched H.264 above")
                };
                let slot_index = apply_picture_guarded(dpb, info)?;
                bottom_poc_by_slot[slot_index] =
                    Some(info.poc.saturating_add(info.delta_poc_bottom));
                slot_index
            };
            // `RefFrameList` carries every post-allocation DPB reference (any
            // slice-header modification may select one), excluding the current
            // slot; the builder also excludes it defensively.
            let (all_refs, bottom_poc_by_slot) = match &self.state {
                SessionState::H264 {
                    dpb,
                    bottom_poc_by_slot,
                    ..
                } => (
                    all_refs_after_insert(dpb, info, slot_index),
                    bottom_poc_by_slot.as_slice(),
                ),
                SessionState::Hevc { .. } => unreachable!("state matched H.264 above"),
            };
            let capacity = self.state.capacity();
            self.next_transient = (transient_index - capacity + 1) % self.transient_count;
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
                capacity,
                bottom_poc_by_slot,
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
            let texture_slots = reference_texture_slots(capacity);
            let mut ref_resources: Vec<Option<ID3D12Resource>> = texture_slots
                .iter()
                .map(|&s| Some(self.resources[s].clone()))
                .collect();
            let mut ref_subresources: Vec<u32> = vec![0; texture_slots.len()];
            let mut ref_heaps: Vec<Option<mf::ID3D12VideoDecoderHeap>> = texture_slots
                .iter()
                .map(|_| Some(self.decoder_heap.clone()))
                .collect();
            let mut input = mf::D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS {
                CompressedBitstream: mf::D3D12_VIDEO_DECODE_COMPRESSED_BITSTREAM {
                    pBuffer: std::mem::ManuallyDrop::new(Some(self.bitstream.clone())),
                    Offset: 0,
                    Size: padded as u64,
                },
                pHeap: std::mem::ManuallyDrop::new(Some(self.decoder_heap.clone())),
                ReferenceFrames: mf::D3D12_VIDEO_DECODE_REFERENCE_FRAMES {
                    NumTexture2Ds: texture_slots.len() as u32,
                    ppTexture2Ds: ref_resources.as_mut_ptr(),
                    pSubresources: ref_subresources.as_mut_ptr(),
                    ppHeaps: ref_heaps.as_mut_ptr(),
                },
                ..Default::default()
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
            let transient_slot = transient_index - capacity;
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
            let copy_barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(lease.resource.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COMMON,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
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
        // HEVC mirrors (dxva.h lines 1177-1332): the local structs must be the SDK's
        // packed bytes, or the driver reads past/through every following field.
        assert_eq!(std::mem::size_of::<PicParamsHevc>(), 232);
        assert_eq!(std::mem::size_of::<QmatrixHevc>(), 1000);
        assert_eq!(std::mem::size_of::<SliceHevcShort>(), 10);
        assert_eq!(std::mem::align_of::<PicParamsHevc>(), 1);
        assert_eq!(
            std::mem::offset_of!(PicParamsHevc, dw_coding_param_tool_flags),
            24
        );
        assert_eq!(std::mem::offset_of!(PicParamsHevc, column_width_minus1), 36);
        assert_eq!(
            std::mem::offset_of!(PicParamsHevc, pic_order_cnt_val_list),
            140
        );
        assert_eq!(
            std::mem::offset_of!(PicParamsHevc, status_report_feedback_number),
            228
        );
    }

    #[test]
    fn pic_params_mirror_the_clip_sps_pps_and_dpb_lists() {
        let clip = crate::mp4::read(H264_CLIP).unwrap();
        let mut parser = Parser::new();
        let mut dpb = Dpb::new(4, 16);
        // AU 0 (IDR): no references yet.
        let au0 = &clip.samples[0];
        let info0 = parser.parse_access_unit(Codec::H264, au0).unwrap();
        let lists0 = dpb.default_ref_lists_for(&info0);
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
        let lists1 = dpb.default_ref_lists_for(&info1);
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
    fn guarded_apply_picture_uses_spec_lists_and_protects_listed_refs() {
        // Full pool (3 slots); the current P picture's spec list names only
        // frame 2 (active count 1). The DPB's protected allocation evicts the
        // lowest-POC unlisted picture (frame 0) and keeps the listed frame 2,
        // while the submitted reference set still carries frame 1 beyond the
        // active count.
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&synthetic_picture(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        let mut current = synthetic_picture(3, 6);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 1;
        current.num_ref_idx_l1_active = 0;
        let lists = dpb.default_ref_lists_for(&current);
        assert_eq!(lists.l0.len(), 1);
        assert_eq!(lists.l0[0].frame_num, 2, "spec list names only frame 2");
        let slot = apply_picture_guarded(&mut dpb, &current).unwrap();
        assert_eq!(dpb.slot_of(3), Some(slot));
        assert_eq!(dpb.slot_of(0), None, "lowest-POC unlisted made room");
        assert!(dpb.slot_of(2).is_some(), "the listed reference survived");
        let refs = all_refs_after_insert(&dpb, &current, slot);
        assert_eq!(
            refs.iter().map(|r| r.frame_num).collect::<Vec<_>>(),
            vec![2, 1],
            "full post-allocation set, beyond the active count"
        );
    }

    #[test]
    fn guarded_apply_picture_surfaces_exhausted_as_reference_evicted() {
        // Capacity 2, full, and the current P picture lists both occupants:
        // every slot is protected, so the DPB returns Exhausted without
        // mutation and the guard surfaces it as the fatal ReferenceEvicted.
        let mut dpb = Dpb::new(2, 16);
        dpb.apply_picture(&synthetic_picture(0, 0)).unwrap();
        dpb.apply_picture(&synthetic_picture(1, 2)).unwrap();
        let mut current = synthetic_picture(2, 4);
        current.slice_type = SliceKind::P;
        current.num_ref_idx_l0_active = 2;
        current.num_ref_idx_l1_active = 0;
        assert_eq!(dpb.default_ref_lists_for(&current).l0.len(), 2);
        assert!(
            matches!(
                apply_picture_guarded(&mut dpb, &current),
                Err(D3d12DecodeError::ReferenceEvicted)
            ),
            "Exhausted must surface as ReferenceEvicted"
        );
        assert_eq!(dpb.len(), 2, "Exhausted mutates nothing");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(1).is_some());
    }

    #[test]
    fn submitted_ref_frame_list_reflects_the_spec_b_list_order() {
        // Six references (short-term past 0/1/2, future 4/5, long-term 3) and a
        // free slot for the current B picture (POC 8). The submitted
        // RefFrameList keeps the spec B list-0 order (past descending POC,
        // future ascending, long-term ascending), and its slot indices
        // dereference the slot-indexed ppTexture2Ds array by identity.
        let mut dpb = Dpb::new(7, 16);
        for (frame_num, poc) in [(0, 0), (1, 2), (2, 4), (3, 6), (4, 10), (5, 12)] {
            dpb.apply_picture(&synthetic_picture(frame_num, poc))
                .unwrap();
        }
        assert!(dpb.mark_long_term(3, 0));
        let mut current = synthetic_picture(6, 8);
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
        let refs = all_refs_after_insert(&dpb, &current, slot);
        assert_eq!(
            refs.iter().map(|r| r.frame_num).collect::<Vec<_>>(),
            vec![2, 1, 0, 4, 5, 3],
            "full submitted set keeps spec B list-0 order"
        );
        let texture_slots = reference_texture_slots(dpb.capacity());
        assert_eq!(texture_slots, (0..7).collect::<Vec<_>>());
        let pp = build_h264_pic_params(&current, &refs, slot, dpb.capacity(), &[], 1).unwrap();
        let ref_frame_list = pp.ref_frame_list;
        for (entry, reference) in ref_frame_list.iter().zip(refs.iter()) {
            assert_eq!(
                *entry,
                h264_pic_entry(
                    reference.slot as u32,
                    reference.long_term_frame_idx.is_some()
                )
            );
            assert_eq!(
                texture_slots[reference.slot], reference.slot,
                "ppTexture2Ds[slot] is that slot's resource"
            );
        }
        assert_eq!(
            ref_frame_list[6], 0xFF,
            "entries past the refs are sentinels"
        );
    }

    #[test]
    fn reference_texture_array_is_indexed_by_dpb_slot() {
        // Drivers dereference ppTexture2Ds by the DXVA PicEntry slot index, so
        // entry i must be slot i's resource for every slot (current included),
        // with NumTexture2Ds = capacity — never a compacted reference list.
        let slots = reference_texture_slots(6);
        assert_eq!(slots.len(), 6);
        for (slot, &indexed) in slots.iter().enumerate() {
            assert_eq!(indexed, slot, "texture index {slot} is DPB slot {slot}");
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

    /// Parses the bundled HEVC clip's access units with Phase 1's HEVC parser.
    fn hevc_clip_pictures() -> Vec<(Vec<u8>, crate::native_decode::HevcPictureInfo)> {
        let clip = crate::mp4::read(crate::latency_bench::HEVC_CLIP).unwrap();
        let mut parser = crate::native_decode::HevcParser::new();
        clip.samples
            .iter()
            .map(|au| {
                let info = parser
                    .parse_access_unit(au)
                    .unwrap_or_else(|e| panic!("HEVC AU parses: {e}"));
                (au.clone(), info)
            })
            .collect()
    }

    #[test]
    fn hevc_pic_params_mirror_the_clip_sps_pps_and_dpb_lists() {
        let pictures = hevc_clip_pictures();
        let (au0, info0) = &pictures[0];
        // Probe documented for the HEVC wave: the bundled clip must be a shape this
        // builder can express (no slice-header RPS, a Main-profile 4:2:0 SPS).
        assert!(info0.is_idr, "first HEVC AU is an IDR");
        assert_eq!(info0.params.chroma_format_idc, 1);
        assert!(!info0.params.separate_colour_plane_flag);
        assert_eq!(info0.params.bit_depth_luma_minus8, 0);
        assert_eq!(info0.params.bit_depth_chroma_minus8, 0);
        assert!(
            !info0.short_term_ref_pic_set_sps_flag || info0.is_idr,
            "IDR carries no RPS"
        );
        let mut dpb = crate::native_decode::HevcPocDpb::new(4);
        let refs = dpb.resolve(info0).unwrap();
        assert!(refs.is_empty(), "an IDR references nothing");
        let slot = dpb.apply(info0, &refs).unwrap();
        let pp = build_hevc_pic_params(info0, &refs, slot, dpb.capacity(), 1).unwrap();
        // Packed-struct fields are copied to locals before asserting (no references).
        let (
            curr_pic,
            curr_poc,
            ref_pic_list,
            st_before,
            st_after,
            lt_curr,
            width_min_cbs,
            max_dpb_minus1,
            feedback,
            format_flags,
            picture_flags,
        ) = (
            pp.curr_pic,
            pp.curr_pic_order_cnt_val,
            pp.ref_pic_list,
            pp.ref_pic_set_st_curr_before,
            pp.ref_pic_set_st_curr_after,
            pp.ref_pic_set_lt_curr,
            pp.pic_width_in_min_cbs_y,
            pp.sps_max_dec_pic_buffering_minus1,
            pp.status_report_feedback_number,
            pp.w_format_and_sequence_info_flags,
            pp.dw_coding_setting_picture_property_flags,
        );
        assert_eq!(curr_pic, hevc_pic_entry(slot as u32, false).unwrap());
        assert_eq!(curr_poc, info0.poc);
        assert_eq!(ref_pic_list, [0xFF; 15], "no references on an IDR");
        assert_eq!(st_before, [0xFF; 8]);
        assert_eq!(st_after, [0xFF; 8]);
        assert_eq!(lt_curr, [0xFF; 8]);
        assert_eq!(
            u32::from(width_min_cbs),
            info0.params.coded_width.div_ceil(8),
            "min CB 8 -> 240 min-CBs across 1920"
        );
        assert_eq!(
            max_dpb_minus1,
            info0.params.max_dec_pic_buffering_minus1
                [usize::from(info0.params.max_sub_layers_minus1.min(6))],
            "the SPS DPB bound of the highest sub-layer"
        );
        assert_eq!(feedback, 1);
        assert_eq!(format_flags & 0b11, 1);
        assert_eq!(picture_flags & (1 << 16), 1 << 16, "IrapPicFlag");
        assert_eq!(picture_flags & (1 << 17), 1 << 17, "IdrPicFlag");

        // Second picture (P) references the IDR's slot; the RPS arrays index
        // RefPicList, whose entry carries the surface slot. The bundled clip
        // signals its RPS in the slice header, which the builder refuses (no
        // parser-exposed RPS bit length); the mapping below uses a copy with the
        // SPS flag set, which changes only the flag, not the resolved set.
        let (au1, info1) = &pictures[1];
        if !info1.is_idr && !info1.short_term_ref_pic_set_sps_flag {
            assert!(
                matches!(
                    build_hevc_pic_params(info1, &[], 0, dpb.capacity(), 1),
                    Err(D3d12DecodeError::BadParams(reason)) if reason.contains("RPS bit length")
                ),
                "a slice-header RPS refuses visibly instead of submitting unparsable bits"
            );
        }
        let mut mapped = info1.clone();
        mapped.short_term_ref_pic_set_sps_flag = true;
        let refs1 = dpb.resolve(&mapped).unwrap();
        assert!(!refs1.is_empty(), "a P picture references the IDR");
        let slot1 = dpb.apply(&mapped, &refs1).unwrap();
        let pp1 = build_hevc_pic_params(&mapped, &refs1, slot1, dpb.capacity(), 2).unwrap();
        let (ref_pic_list1, pocs1, st_before1) = (
            pp1.ref_pic_list,
            pp1.pic_order_cnt_val_list,
            pp1.ref_pic_set_st_curr_before,
        );
        let used_s0 = mapped
            .short_term_ref_pic_set
            .used_by_curr_pic_s0
            .iter()
            .filter(|&&used| used)
            .count();
        assert_eq!(
            ref_pic_list1[0],
            hevc_pic_entry(refs1[0].slot as u32, false).unwrap()
        );
        assert_eq!(pocs1[0], refs1[0].poc);
        assert_eq!(st_before1[0], 0);
        if used_s0 == 0 {
            assert_eq!(st_before1, [0xFF; 8]);
        }
        for entry in &ref_pic_list1[refs1.len()..] {
            assert_eq!(*entry, 0xFF, "entries past the references are sentinels");
        }
        let _ = (au0, au1);
    }

    #[test]
    fn hevc_slice_packing_and_control_match_phase1_ranges() {
        let pictures = hevc_clip_pictures();
        let (au, info) = &pictures[0];
        let (packed, ranges) = pack_hevc_slices(au, info).unwrap();
        let control = build_hevc_slice_control(&ranges);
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
                (3 + (slice.nal_range.end - slice.nal_range.start)) as u32
            );
            assert_eq!(bad, 0);
            let at = location as usize;
            assert_eq!(
                &packed[at..at + 3],
                &[0, 0, 1],
                "3-byte start code per slice (dxva2_hevc.c)"
            );
            assert_eq!(
                &packed[at + 3..at + bytes as usize],
                &au[slice.nal_range.clone()],
                "packed bytes are the Phase-1 NAL range verbatim"
            );
            expect_offset += bytes;
        }
        assert_eq!(packed.len() as u32, expect_offset);
    }

    #[test]
    fn hevc_qmatrix_mirrors_the_active_scaling_lists() {
        let pictures = hevc_clip_pictures();
        let params = &pictures[0].1.params;
        let qm = build_hevc_qmatrix(params).unwrap();
        let default_lists;
        let lists = if params.pps_scaling_list_data_present_flag {
            &params.pps_scaling_lists
        } else if params.scaling_list_data_present_flag {
            &params.scaling_lists
        } else {
            default_lists = hevc_default_scaling_lists();
            &default_lists
        };
        assert_eq!(qm.uc_scaling_lists0, lists.scaling_list_4x4);
        assert_eq!(qm.uc_scaling_lists1, lists.scaling_list_8x8);
        assert_eq!(qm.uc_scaling_lists2, lists.scaling_list_16x16);
        assert_eq!(qm.uc_scaling_lists3[0], lists.scaling_list_32x32[0]);
        assert_eq!(qm.uc_scaling_lists3[1], lists.scaling_list_32x32[3]);
        assert_eq!(
            qm.uc_scaling_list_dc_coef_size_id2[0],
            (i32::from(lists.scaling_list_dc_coef_minus8_16x16[0]) + 8) as u8
        );
        // DXVA 32x32 slot 1 is matrix 3 (FFmpeg's `sl_dc[1][i * 3]`), not matrix 1.
        assert_eq!(
            qm.uc_scaling_list_dc_coef_size_id3[0],
            (i32::from(lists.scaling_list_dc_coef_minus8_32x32[0]) + 8) as u8
        );
        assert_eq!(
            qm.uc_scaling_list_dc_coef_size_id3[1],
            (i32::from(lists.scaling_list_dc_coef_minus8_32x32[3]) + 8) as u8
        );
        assert_eq!(hevc_uses_qmatrix(params), params.scaling_list_enabled_flag);
    }

    #[test]
    fn hevc_qmatrix_fills_the_spec_defaults_when_no_scaling_data_is_present() {
        // scaling_list_enabled with neither SPS nor PPS data: the active lists are
        // HEVC Table 7-5/7-6 defaults, never the parser's all-zero placeholder.
        let pictures = hevc_clip_pictures();
        let mut params = pictures[0].1.params.clone();
        params.scaling_list_enabled_flag = true;
        params.scaling_list_data_present_flag = false;
        params.scaling_lists = HevcScalingLists::default();
        params.pps_scaling_list_data_present_flag = false;
        params.pps_scaling_lists = HevcScalingLists::default();
        let qm = build_hevc_qmatrix(&params).unwrap();
        assert_eq!(qm.uc_scaling_lists0[0], [16; 16]);
        assert_eq!(qm.uc_scaling_lists1[0], HEVC_DEFAULT_SCALING_LIST_INTRA);
        assert_eq!(qm.uc_scaling_lists1[3], HEVC_DEFAULT_SCALING_LIST_INTER);
        assert_eq!(qm.uc_scaling_lists2[0], HEVC_DEFAULT_SCALING_LIST_INTRA);
        assert_eq!(qm.uc_scaling_lists2[5], HEVC_DEFAULT_SCALING_LIST_INTER);
        assert_eq!(qm.uc_scaling_lists3[0], HEVC_DEFAULT_SCALING_LIST_INTRA);
        assert_eq!(qm.uc_scaling_lists3[1], HEVC_DEFAULT_SCALING_LIST_INTER);
        assert_eq!(
            qm.uc_scaling_list_dc_coef_size_id2, [16; 6],
            "default DC coefficient is 16 (minus8 = 8)"
        );
        assert_eq!(qm.uc_scaling_list_dc_coef_size_id3, [16; 2]);
        assert!(
            qm.uc_scaling_lists1.iter().all(|list| list != &[0; 64]),
            "no zero scaling list is ever submitted"
        );
    }

    #[test]
    fn hevc_pic_params_refuse_slots_outside_the_dpb_and_sentinels() {
        let dpb = crate::native_decode::HevcPocDpb::new(4);
        let pictures = hevc_clip_pictures();
        let info = &pictures[0].1;
        assert!(
            matches!(
                build_hevc_pic_params(info, &[], 4, dpb.capacity(), 1),
                Err(D3d12DecodeError::BadParams(reason)) if reason.contains("current slot")
            ),
            "CurrPic >= dpb_capacity would index past the texture array"
        );
        assert!(matches!(
            hevc_pic_entry(0x7F, false),
            Err(D3d12DecodeError::BadParams(_))
        ));
        assert!(matches!(
            hevc_pic_entry(0xFF, true),
            Err(D3d12DecodeError::BadParams(_))
        ));
        assert_eq!(hevc_pic_entry(0x7E, true).unwrap(), 0xFE);
        assert_eq!(hevc_pic_entry(0, false).unwrap(), 0x00);
    }

    #[test]
    fn hevc_slice_header_rps_is_refused_for_non_idr_pictures() {
        let pictures = hevc_clip_pictures();
        let (_, info) = &pictures[1];
        let mut info = info.clone();
        info.is_idr = false;
        info.short_term_ref_pic_set_sps_flag = false;
        let dpb = crate::native_decode::HevcPocDpb::new(4);
        assert!(
            matches!(
                build_hevc_pic_params(&info, &[], 0, dpb.capacity(), 1),
                Err(D3d12DecodeError::BadParams(reason)) if reason.contains("RPS bit length")
            ),
            "a slice-header RPS refuses visibly instead of submitting unparsable bits"
        );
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
