//! The shapes the native decoders exchange: codec parameters derived from SPS/PPS, per-picture
//! slice and reference-marking info for hardware session parameters (Vulkan Video `Std*` video
//! structs, DXVA pic params, VA-API picture params), and the parse error type. Pure data, no
//! GPU or FFI types: Phase 2 maps these onto each API's structs.

use std::fmt;
use std::ops::Range;

/// The coded picture's codec. Mirrors `mp4::Codec` (the bench-clip reader) without depending
/// on it: this layer consumes whatever access units the pipeline hands it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264/AVC (nal_unit types per `framing::h264_nal_type`).
    H264,
    /// HEVC/H.265 (`framing::hevc_nal_type`); `UnsupportedPhase1` until Phase 2.
    Hevc,
    /// AV1 (OBU stream); `UnsupportedPhase1` until Phase 2.
    Av1,
}

/// Slice kind, normalised from whichever syntax the codec uses (H.264 slice_type 0..=4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SliceKind {
    /// Intra slice.
    I,
    /// Predictive slice.
    P,
    /// Bidirectional slice.
    B,
    /// Switching predictive slice.
    Sp,
    /// Switching intra slice.
    Si,
}

/// Parameters a hardware decoder session is created from, derived from the active SPS/PPS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecParams {
    pub codec: Codec,
    /// `profile_idc` from the SPS.
    pub profile_idc: u32,
    /// `level_idc` from the SPS (e.g. 42 for level 4.2).
    pub level_idc: u32,
    /// `chroma_format_idc` from the SPS (1 is 4:2:0).
    pub chroma_format_idc: u8,
    /// Luma bit depth (8 + `bit_depth_luma_minus8`).
    pub bit_depth_luma: u8,
    /// Chroma bit depth (8 + `bit_depth_chroma_minus8`); equal to luma in the common case.
    pub bit_depth_chroma: u8,
    /// Coded size in samples, before SPS cropping.
    pub coded_width: u32,
    pub coded_height: u32,
    /// Display size in samples, after SPS cropping (what the presenter shows).
    pub display_width: u32,
    pub display_height: u32,
    /// `max_num_ref_frames` from the SPS: sizes the DPB as `dpb::Dpb::new` consumes it.
    pub max_num_ref_frames: u32,
    /// Codec-specific session detail (H.264 in Phase 1).
    pub h264: Option<H264Params>,
}

/// The H.264 SPS/PPS fields session parameters need beyond `CodecParams`: everything the
/// Vulkan Video session structs (`StdVideoH264SequenceParameterSet` /
/// `StdVideoH264PictureParameterSet` / `StdVideoH264ScalingLists` / VUI) mirror, scaling
/// lists included. The lists are the fully resolved ones: defaults and the spec's fallback
/// inference are already applied by the parser (its `scaling_lists_*` fields), so a hardware
/// session can be handed them verbatim when the corresponding present flag is set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264Params {
    pub sps_id: u8,
    pub pps_id: u8,
    pub constraint_set0_flag: bool,
    pub constraint_set1_flag: bool,
    pub constraint_set2_flag: bool,
    pub constraint_set3_flag: bool,
    pub constraint_set4_flag: bool,
    pub constraint_set5_flag: bool,
    pub separate_colour_plane_flag: bool,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    /// `pic_width_in_mbs_minus1` from the SPS.
    pub pic_width_in_mbs_minus1: u32,
    /// `pic_height_in_map_units_minus1` from the SPS.
    pub pic_height_in_map_units_minus1: u32,
    pub frame_cropping_flag: bool,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
    /// Whether the SPS carries scaling lists (`seq_scaling_matrix_present_flag`).
    pub seq_scaling_matrix_present_flag: bool,
    /// Resolved SPS 4x4 scaling lists, 6 entries of 16.
    pub scaling_lists_4x4: [[u8; 16]; 6],
    /// Resolved SPS 8x8 scaling lists, 6 entries of 64.
    pub scaling_lists_8x8: [[u8; 64]; 6],
    /// Whether the PPS carries scaling lists (`pic_scaling_matrix_present_flag`).
    pub pic_scaling_matrix_present_flag: bool,
    /// Resolved PPS 4x4 scaling lists (the SPS lists when the PPS flag is unset).
    pub pps_scaling_lists_4x4: [[u8; 16]; 6],
    /// Resolved PPS 8x8 scaling lists (the SPS lists when the PPS flag is unset).
    pub pps_scaling_lists_8x8: [[u8; 64]; 6],
    /// VUI parameters, when the SPS carries them. HRD parameter sets stay in the parser;
    /// their present flags are mirrored so a session builder can refuse rather than guess.
    pub vui: Option<H264VuiParams>,
    /// `log2_max_frame_num_minus4`; `MaxFrameNum = 2^(value + 4)`.
    pub log2_max_frame_num_minus4: u8,
    /// 0, 1 or 2 (H.264 §8.2.1).
    pub pic_order_cnt_type: u8,
    /// Type 0 only: `log2_max_pic_order_cnt_lsb_minus4`.
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    /// Type 0 only.
    pub delta_pic_order_always_zero_flag: bool,
    /// Type 0/1 only: POC step for non-reference pictures.
    pub offset_for_non_ref_pic: i32,
    /// Type 1 only.
    pub offset_for_top_to_bottom_field: i32,
    /// Type 1 only: length of the offset cycle (0 when the cycle is unused).
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    /// Type 1 only: per-cycle POC offsets, `num_ref_frames_in_pic_order_cnt_cycle` entries.
    pub offset_for_ref_frame: Vec<i32>,
    /// Type 1 only: sum of one full cycle of `offset_for_ref_frame`.
    pub expected_delta_per_pic_order_cnt_cycle: i32,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    pub gaps_in_frame_num_value_allowed_flag: bool,
    /// PPS entropy coding mode (1 = CABAC).
    pub entropy_coding_mode_flag: bool,
    /// PPS `bottom_field_pic_order_in_frame_present_flag` (delta POC bottom present).
    pub bottom_field_pic_order_in_frame_present_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub deblocking_filter_control_present_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub transform_8x8_mode_flag: bool,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
}

/// The SPS VUI scalar fields a hardware session mirrors (`StdVideoH264SequenceParameterSetVui`):
/// the parser's VUI without its HRD parameter sets (the present flags below say whether the
/// masked-out HRD data existed, so a builder that needs it fails visibly instead of guessing).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264VuiParams {
    pub aspect_ratio_info_present_flag: bool,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,
    pub overscan_info_present_flag: bool,
    pub overscan_appropriate_flag: bool,
    pub video_signal_type_present_flag: bool,
    pub video_format: u8,
    pub video_full_range_flag: bool,
    pub colour_description_present_flag: bool,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub chroma_loc_info_present_flag: bool,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub timing_info_present_flag: bool,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: bool,
    pub nal_hrd_parameters_present_flag: bool,
    pub vcl_hrd_parameters_present_flag: bool,
    pub low_delay_hrd_flag: bool,
    pub pic_struct_present_flag: bool,
    pub bitstream_restriction_flag: bool,
    pub motion_vectors_over_pic_boundaries_flag: bool,
    pub max_bytes_per_pic_denom: u32,
    pub max_bits_per_mb_denom: u32,
    pub log2_max_mv_length_horizontal: u32,
    pub log2_max_mv_length_vertical: u32,
    pub max_num_reorder_frames: u32,
    pub max_dec_frame_buffering: u32,
}

/// One slice's location and header extent inside its access unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceInfo {
    /// The slice NAL payload range (NAL header byte included) in the access unit. Phase 2
    /// feeds hardware decoders from exactly this range.
    pub nal_range: Range<usize>,
    /// `first_mb_in_slice` from the slice header; 0 marks a picture's first slice.
    pub first_mb_in_slice: u32,
    /// Slice header size in RBSP bits, behind the NAL header byte (cros-codecs accounting).
    pub header_bit_size: usize,
    /// Emulation-prevention bytes inside the slice header, as counted by the parser. The
    /// slice *data* of this NAL starts `ceil(header_bit_size / 8)` RBSP bytes plus these
    /// bytes after the NAL header byte; Phase 2 recomputes the exact feeding offset.
    pub header_emulation_prevention_bytes: usize,
}

/// One `memory_management_control_operation` (H.264 table 7-9), normalised. Field meaning
/// follows `operation` exactly as in the spec; `dpb` resolves the pic_num-relative fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmcoOp {
    /// 1..=6.
    pub operation: u8,
    /// Ops 1 and 3: the marked picture's PicNum is the current PicNum minus this value minus 1.
    pub difference_of_pic_nums_minus1: u32,
    /// Op 2: `LongTermPicNum` of the long-term picture to unmark.
    pub long_term_pic_num: u32,
    /// Ops 3 and 6: long-term frame index to assign.
    pub long_term_frame_idx: u32,
    /// Ops 4 and 5: `max_long_term_frame_idx_plus1` carried by the operation.
    pub max_long_term_frame_idx_plus1: u32,
}

/// Decoded reference picture marking (H.264 §7.3.3.3) for one picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefMarking {
    /// `adaptive_ref_pic_marking_mode_flag`: false selects sliding-window (mode 0) marking,
    /// true applies `ops` in order (mode 1).
    pub adaptive: bool,
    /// IDR only: prior pictures produce no output before this one.
    pub no_output_of_prior_pics_flag: bool,
    /// IDR only: this picture is marked long-term with index 0 instead of short-term.
    pub long_term_reference_flag: bool,
    /// Mode 1 operations in signalled order; empty in mode 0.
    pub ops: Vec<MmcoOp>,
}

/// One `modification_of_pic_nums_idc` entry (H.264 §7.3.3.2), carried through for Phase 2
/// list construction; Phase 1's DPB builds default lists only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefPicListModification {
    pub modification_of_pic_nums_idc: u32,
    pub abs_diff_pic_num_minus1: u32,
    pub long_term_pic_num: u32,
}

/// Everything parsed from one coded picture: the session parameters in force, the picture's
/// identity for the DPB (`frame_num`/`poc`), slice layout, reference marking and the explicit
/// reference inputs (active ref counts and list modifications) a hardware session needs, so
/// the DPB can invalidate ranges on packet loss with Moonlight RFI semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct PictureInfo {
    pub codec: Codec,
    /// Active codec parameters (cloned from the parser's cache; cheap and small).
    pub params: CodecParams,
    /// H.264 `frame_num` syntax value; HEVC/AV1 gain their own identity field in Phase 2.
    pub frame_num: u32,
    /// Full picture order count (top field for frame pictures; see `poc` module).
    pub poc: i32,
    /// POC least significant bits as signalled (type 0) or the low bits of `poc`.
    pub poc_lsb: u32,
    /// POC most significant bits (type 0 derivation; 0 for types 1/2 by construction).
    pub poc_msb: i32,
    /// `delta_pic_order_cnt_bottom`: bottom field POC minus top field POC (0 for frames
    /// without the PPS flag).
    pub delta_poc_bottom: i32,
    pub slice_type: SliceKind,
    pub is_idr: bool,
    /// `idr_pic_id`, meaningful only when `is_idr` (kept for session params).
    pub idr_pic_id: u16,
    /// `nal_ref_idc` of the picture's slices; 0 marks a non-reference picture.
    pub nal_ref_idc: u8,
    /// Whether the picture is kept as a reference (`nal_ref_idc != 0`).
    pub is_reference: bool,
    pub ref_marking: RefMarking,
    /// Active reference counts from the first slice header (+1 applied).
    pub num_ref_idx_l0_active: u8,
    pub num_ref_idx_l1_active: u8,
    pub ref_list_modification_l0: Vec<RefPicListModification>,
    pub ref_list_modification_l1: Vec<RefPicListModification>,
    /// Every slice of the picture, in decoding order (bounded by the parser).
    pub slices: Vec<SliceInfo>,
    /// Dynamic HDR metadata found in this access unit's SEI/RPU payloads.
    pub sei: crate::native_decode::SeiMetadata,
}

/// Why an access unit did not parse into a `PictureInfo`. Malformed input is an error value,
/// never a panic, so a damaged stream degrades into a dropped picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The codec's parser is not wired in yet (HEVC/AV1 in Phase 1).
    UnsupportedPhase1(Codec),
    /// No slice NAL unit (hence no picture) in the access unit.
    NoVclNal,
    /// A slice references SPS/PPS that no earlier NAL unit defined.
    MissingParameterSets,
    /// The bitstream itself is malformed (message from the underlying parser).
    Malformed(String),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPhase1(codec) => {
                write!(f, "{codec:?} native parsing is not wired in yet (Phase 1)")
            }
            Self::NoVclNal => write!(f, "no slice NAL unit in access unit"),
            Self::MissingParameterSets => write!(f, "slice without SPS/PPS"),
            Self::Malformed(why) => write!(f, "malformed access unit: {why}"),
        }
    }
}

impl std::error::Error for ParseError {}
