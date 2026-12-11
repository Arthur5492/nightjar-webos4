//! H.264 access-unit parsing for the native decoders. SPS/PPS/slice-header syntax (scaling
//! lists, VUI skipping, prediction-weight and reference-list-modification tables, MMCO
//! parsing) is delegated to `cros-codecs` 0.0.6's stateless parser with default features
//! only — no backend (VA-API/V4L2) code is linked. This module maps its results onto
//! `PictureInfo`: codec parameters from the active SPS/PPS, slice NAL ranges in AU
//! coordinates, normalised reference marking, and the POC from `poc.rs` (the crate computes
//! final POC only inside its reorder-oriented DPB, so the value is derived here). Probe
//! evidence for the route decision lives in `native_decode.rs`'s header.

use std::io::Cursor;

use cros_codecs::codec::h264::parser::{
    Nalu, NaluType, Parser as CrosParser, SliceType as CrosSliceType,
};

use super::hdr;
use super::poc::{PocInput, PocState};
use super::types::{
    Codec, CodecParams, H264Params, MmcoOp, ParseError, PictureInfo, RefMarking,
    RefPicListModification, SliceInfo, SliceKind,
};

/// Upper bound on slices per picture accepted in one access unit; real streams use a
/// handful, and the bound keeps a corrupt AU from allocating without limit.
const MAX_SLICES_PER_PICTURE: usize = 4096;

/// Stateful H.264 parser: parameter sets register as their NAL units are seen and stay
/// active across access units, as do the POC derivation's cross-picture values.
#[derive(Debug)]
pub struct H264Parser {
    cros: CrosParser,
    poc: PocState,
    params: Option<CodecParams>,
    /// SPS id the cached `params` (and POC state) belong to; a change resets POC state.
    sequence_sps_id: Option<u8>,
    /// A SPS/PPS NAL was parsed since `params` was built.
    params_dirty: bool,
}

impl Default for H264Parser {
    fn default() -> Self {
        Self {
            cros: CrosParser::default(),
            poc: PocState::new(),
            params: None,
            sequence_sps_id: None,
            params_dirty: false,
        }
    }
}

/// The pic-wide slice-header fields `PictureInfo` is built from (the first slice's).
struct FirstSlice {
    slice_type: SliceKind,
    frame_num: u32,
    pic_order_cnt_lsb: u16,
    delta_pic_order_cnt_bottom: i32,
    delta_pic_order_cnt0: i32,
    delta_pic_order_cnt1: i32,
    field_pic_flag: bool,
    bottom_field_flag: bool,
    is_idr: bool,
    idr_pic_id: u16,
    nal_ref_idc: u8,
    pic_parameter_set_id: u8,
    first_mb_in_slice: u32,
    num_ref_idx_l0_active: u8,
    num_ref_idx_l1_active: u8,
    ref_marking: RefMarking,
    ref_list_modification_l0: Vec<RefPicListModification>,
    ref_list_modification_l1: Vec<RefPicListModification>,
}

impl H264Parser {
    /// Parses one Annex-B H.264 access unit. Malformed input returns `Err` (never panics);
    /// `params_dirty` tracking means a truncated AU that fails mid-way simply leaves the
    /// previously registered sets active for the next unit.
    pub fn parse_access_unit(&mut self, au: &[u8]) -> Result<PictureInfo, ParseError> {
        let mut cursor = Cursor::new(au);
        let mut first: Option<FirstSlice> = None;
        let mut slices: Vec<SliceInfo> = Vec::new();
        loop {
            let nalu = match Nalu::next(&mut cursor) {
                Ok(nalu) => nalu,
                Err(_) => break,
            };
            match nalu.header.type_ {
                NaluType::Sps => {
                    self.cros
                        .parse_sps(&nalu)
                        .map_err(|e| ParseError::Malformed(brief(e)))?;
                    self.params_dirty = true;
                }
                NaluType::Pps => {
                    self.cros
                        .parse_pps(&nalu)
                        .map_err(|e| ParseError::Malformed(brief(e)))?;
                    self.params_dirty = true;
                }
                NaluType::Slice | NaluType::SliceIdr => {
                    if slices.len() >= MAX_SLICES_PER_PICTURE {
                        return Err(ParseError::Malformed(
                            "too many slices in one access unit".into(),
                        ));
                    }
                    let nal_range = cros_nal_range(au, &nalu)?;
                    let nal_ref_idc = nalu.header.ref_idc;
                    let is_idr = nalu.header.idr_pic_flag;
                    let slice = match self.cros.parse_slice_header(nalu) {
                        Ok(slice) => slice,
                        Err(e) => {
                            return Err(if self.params.is_none() && !self.params_dirty {
                                ParseError::MissingParameterSets
                            } else {
                                ParseError::Malformed(brief(e))
                            });
                        }
                    };
                    let header = &slice.header;
                    slices.push(SliceInfo {
                        nal_range,
                        first_mb_in_slice: header.first_mb_in_slice,
                        header_bit_size: header.header_bit_size,
                        header_emulation_prevention_bytes: header.n_emulation_prevention_bytes,
                    });
                    let mapped = FirstSlice {
                        slice_type: match header.slice_type {
                            CrosSliceType::P => SliceKind::P,
                            CrosSliceType::B => SliceKind::B,
                            CrosSliceType::I => SliceKind::I,
                            CrosSliceType::Sp => SliceKind::Sp,
                            CrosSliceType::Si => SliceKind::Si,
                        },
                        frame_num: u32::from(header.frame_num),
                        pic_order_cnt_lsb: header.pic_order_cnt_lsb,
                        delta_pic_order_cnt_bottom: header.delta_pic_order_cnt_bottom,
                        delta_pic_order_cnt0: header.delta_pic_order_cnt[0],
                        delta_pic_order_cnt1: header.delta_pic_order_cnt[1],
                        field_pic_flag: header.field_pic_flag,
                        bottom_field_flag: header.bottom_field_flag,
                        is_idr,
                        idr_pic_id: header.idr_pic_id,
                        nal_ref_idc,
                        pic_parameter_set_id: header.pic_parameter_set_id,
                        first_mb_in_slice: header.first_mb_in_slice,
                        num_ref_idx_l0_active: active_count(header.num_ref_idx_l0_active_minus1),
                        num_ref_idx_l1_active: active_count(header.num_ref_idx_l1_active_minus1),
                        ref_marking: RefMarking {
                            adaptive: header
                                .dec_ref_pic_marking
                                .adaptive_ref_pic_marking_mode_flag,
                            no_output_of_prior_pics_flag: header
                                .dec_ref_pic_marking
                                .no_output_of_prior_pics_flag,
                            long_term_reference_flag: header
                                .dec_ref_pic_marking
                                .long_term_reference_flag,
                            ops: header
                                .dec_ref_pic_marking
                                .inner
                                .iter()
                                .map(|op| MmcoOp {
                                    operation: op.memory_management_control_operation,
                                    difference_of_pic_nums_minus1: op.difference_of_pic_nums_minus1,
                                    long_term_pic_num: op.long_term_pic_num,
                                    long_term_frame_idx: op.long_term_frame_idx,
                                    max_long_term_frame_idx_plus1: op
                                        .max_long_term_frame_idx
                                        .to_value_plus1(),
                                })
                                .collect(),
                        },
                        ref_list_modification_l0: map_ref_mods(
                            &header.ref_pic_list_modification_l0,
                        ),
                        ref_list_modification_l1: map_ref_mods(
                            &header.ref_pic_list_modification_l1,
                        ),
                    };
                    let replace = match &first {
                        None => true,
                        Some(previous) => {
                            previous.first_mb_in_slice != 0 && mapped.first_mb_in_slice == 0
                        }
                    };
                    if replace {
                        first = Some(mapped);
                    }
                }
                _ => {}
            }
        }
        let first = first.ok_or(ParseError::NoVclNal)?;
        let params = self.active_params(first.pic_parameter_set_id)?;
        let h264_params = params
            .h264
            .as_ref()
            .ok_or(ParseError::MissingParameterSets)?;
        let is_reference = first.nal_ref_idc != 0;
        let current_has_mmco_5 = first.ref_marking.ops.iter().any(|op| op.operation == 5);
        let poc = self.poc.compute(
            h264_params,
            PocInput {
                frame_num: first.frame_num,
                pic_order_cnt_lsb: first.pic_order_cnt_lsb,
                delta_pic_order_cnt_bottom: first.delta_pic_order_cnt_bottom,
                delta_pic_order_cnt0: first.delta_pic_order_cnt0,
                delta_pic_order_cnt1: first.delta_pic_order_cnt1,
                is_idr: first.is_idr,
                is_reference,
                field_pic_flag: first.field_pic_flag,
                bottom_field_flag: first.bottom_field_flag,
                current_has_mmco_5,
            },
        );
        Ok(PictureInfo {
            codec: Codec::H264,
            params: params.clone(),
            frame_num: first.frame_num,
            poc: poc.picture,
            poc_lsb: poc.lsb,
            poc_msb: poc.msb,
            delta_poc_bottom: poc.bottom - poc.top,
            slice_type: first.slice_type,
            is_idr: first.is_idr,
            idr_pic_id: first.idr_pic_id,
            nal_ref_idc: first.nal_ref_idc,
            is_reference,
            ref_marking: first.ref_marking,
            num_ref_idx_l0_active: first.num_ref_idx_l0_active,
            num_ref_idx_l1_active: first.num_ref_idx_l1_active,
            ref_list_modification_l0: first.ref_list_modification_l0,
            ref_list_modification_l1: first.ref_list_modification_l1,
            slices,
            sei: hdr::sei_metadata(Codec::H264, au),
        })
    }

    /// The cached session parameters for `pps_id`, rebuilding from the registered SPS/PPS
    /// when a parameter set arrived (or a different PPS is now in use). A new SPS id starts
    /// a new sequence, which resets POC state before the picture that uses it is derived.
    fn active_params(&mut self, pps_id: u8) -> Result<CodecParams, ParseError> {
        let stale = self.params_dirty
            || self
                .params
                .as_ref()
                .is_none_or(|p| p.h264.as_ref().is_none_or(|h| h.pps_id != pps_id));
        if !stale {
            return Ok(self.params.as_ref().expect("checked above").clone());
        }
        let pps = self
            .cros
            .get_pps(pps_id)
            .ok_or(ParseError::MissingParameterSets)?;
        let sps = self
            .cros
            .get_sps(pps.seq_parameter_set_id)
            .ok_or(ParseError::MissingParameterSets)?;
        let params = build_params(sps, pps);
        if self.sequence_sps_id
            != Some(params.h264.as_ref().expect("h264 params just built").sps_id)
        {
            self.poc = PocState::new();
            self.sequence_sps_id = params.h264.as_ref().map(|h| h.sps_id);
        }
        self.params = Some(params.clone());
        self.params_dirty = false;
        Ok(params)
    }
}

/// `num_ref_idx_*_active_minus1` (u8 in the header) to the active count, saturating.
fn active_count(minus1: u8) -> u8 {
    u16::from(minus1).saturating_add(1).min(u16::from(u8::MAX)) as u8
}

fn map_ref_mods(
    mods: &[cros_codecs::codec::h264::parser::RefPicListModification],
) -> Vec<RefPicListModification> {
    mods.iter()
        .map(|m| RefPicListModification {
            modification_of_pic_nums_idc: u32::from(m.modification_of_pic_nums_idc),
            abs_diff_pic_num_minus1: m.abs_diff_pic_num_minus1,
            long_term_pic_num: m.long_term_pic_num,
        })
        .collect()
}

/// Trims a cros-codecs error string to a bounded message for `ParseError::Malformed`.
fn brief(error: String) -> String {
    error.chars().take(160).collect()
}

/// The NAL payload's range in AU coordinates, derived from the borrowed backing slice the
/// cros-codecs `Nalu` was scanned from (the same `au` the cursor reads).
fn cros_nal_range(au: &[u8], nalu: &Nalu<'_>) -> Result<std::ops::Range<usize>, ParseError> {
    let base = au.as_ptr() as usize;
    let start = (nalu.data.as_ptr() as usize)
        .checked_sub(base)
        .ok_or_else(|| ParseError::Malformed("nal unit outside access unit".into()))?
        + nalu.offset;
    let end = start
        .checked_add(nalu.size)
        .ok_or_else(|| ParseError::Malformed("nal unit overflows access unit".into()))?;
    if end > au.len() {
        return Err(ParseError::Malformed(
            "nal unit overruns access unit".into(),
        ));
    }
    Ok(start..end)
}

/// Mirrors the active SPS/PPS into `CodecParams` (owned copies; the cros types stay borrowed
/// from the parser's registry for Phase 2's remaining session fields).
fn build_params(
    sps: &cros_codecs::codec::h264::parser::Sps,
    pps: &cros_codecs::codec::h264::parser::Pps,
) -> CodecParams {
    let coded_width = (u32::from(sps.pic_width_in_mbs_minus1) + 1) * 16;
    let coded_height = (if sps.frame_mbs_only_flag { 1 } else { 2 })
        * (u32::from(sps.pic_height_in_map_units_minus1) + 1)
        * 16;
    let visible = sps.visible_rectangle();
    CodecParams {
        codec: Codec::H264,
        profile_idc: u32::from(sps.profile_idc),
        level_idc: sps.level_idc as u32,
        chroma_format_idc: sps.chroma_format_idc,
        bit_depth_luma: sps.bit_depth_luma_minus8 + 8,
        bit_depth_chroma: sps.bit_depth_chroma_minus8 + 8,
        coded_width,
        coded_height,
        display_width: visible.max.x - visible.min.x,
        display_height: visible.max.y - visible.min.y,
        max_num_ref_frames: u32::from(sps.max_num_ref_frames),
        h264: Some(H264Params {
            sps_id: sps.seq_parameter_set_id,
            pps_id: pps.pic_parameter_set_id,
            constraint_set0_flag: sps.constraint_set0_flag,
            constraint_set1_flag: sps.constraint_set1_flag,
            constraint_set2_flag: sps.constraint_set2_flag,
            constraint_set3_flag: sps.constraint_set3_flag,
            constraint_set4_flag: sps.constraint_set4_flag,
            constraint_set5_flag: sps.constraint_set5_flag,
            separate_colour_plane_flag: sps.separate_colour_plane_flag,
            qpprime_y_zero_transform_bypass_flag: sps.qpprime_y_zero_transform_bypass_flag,
            pic_width_in_mbs_minus1: u32::from(sps.pic_width_in_mbs_minus1),
            pic_height_in_map_units_minus1: u32::from(sps.pic_height_in_map_units_minus1),
            frame_cropping_flag: sps.frame_cropping_flag,
            frame_crop_left_offset: sps.frame_crop_left_offset,
            frame_crop_right_offset: sps.frame_crop_right_offset,
            frame_crop_top_offset: sps.frame_crop_top_offset,
            frame_crop_bottom_offset: sps.frame_crop_bottom_offset,
            seq_scaling_matrix_present_flag: sps.seq_scaling_matrix_present_flag,
            scaling_lists_4x4: sps.scaling_lists_4x4,
            scaling_lists_8x8: sps.scaling_lists_8x8,
            pic_scaling_matrix_present_flag: pps.pic_scaling_matrix_present_flag,
            pps_scaling_lists_4x4: pps.scaling_lists_4x4,
            pps_scaling_lists_8x8: pps.scaling_lists_8x8,
            vui: sps.vui_parameters_present_flag.then(|| {
                let vui = &sps.vui_parameters;
                super::types::H264VuiParams {
                    aspect_ratio_info_present_flag: vui.aspect_ratio_info_present_flag,
                    aspect_ratio_idc: vui.aspect_ratio_idc,
                    sar_width: vui.sar_width,
                    sar_height: vui.sar_height,
                    overscan_info_present_flag: vui.overscan_info_present_flag,
                    overscan_appropriate_flag: vui.overscan_appropriate_flag,
                    video_signal_type_present_flag: vui.video_signal_type_present_flag,
                    video_format: vui.video_format,
                    video_full_range_flag: vui.video_full_range_flag,
                    colour_description_present_flag: vui.colour_description_present_flag,
                    colour_primaries: vui.colour_primaries,
                    transfer_characteristics: vui.transfer_characteristics,
                    matrix_coefficients: vui.matrix_coefficients,
                    chroma_loc_info_present_flag: vui.chroma_loc_info_present_flag,
                    chroma_sample_loc_type_top_field: vui.chroma_sample_loc_type_top_field,
                    chroma_sample_loc_type_bottom_field: vui.chroma_sample_loc_type_bottom_field,
                    timing_info_present_flag: vui.timing_info_present_flag,
                    num_units_in_tick: vui.num_units_in_tick,
                    time_scale: vui.time_scale,
                    fixed_frame_rate_flag: vui.fixed_frame_rate_flag,
                    nal_hrd_parameters_present_flag: vui.nal_hrd_parameters_present_flag,
                    vcl_hrd_parameters_present_flag: vui.vcl_hrd_parameters_present_flag,
                    low_delay_hrd_flag: vui.low_delay_hrd_flag,
                    pic_struct_present_flag: vui.pic_struct_present_flag,
                    bitstream_restriction_flag: vui.bitstream_restriction_flag,
                    motion_vectors_over_pic_boundaries_flag: vui
                        .motion_vectors_over_pic_boundaries_flag,
                    max_bytes_per_pic_denom: vui.max_bytes_per_pic_denom,
                    max_bits_per_mb_denom: vui.max_bits_per_mb_denom,
                    log2_max_mv_length_horizontal: vui.log2_max_mv_length_horizontal,
                    log2_max_mv_length_vertical: vui.log2_max_mv_length_vertical,
                    max_num_reorder_frames: vui.max_num_reorder_frames,
                    max_dec_frame_buffering: vui.max_dec_frame_buffering,
                }
            }),
            log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4,
            pic_order_cnt_type: sps.pic_order_cnt_type,
            log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic: sps.offset_for_non_ref_pic,
            offset_for_top_to_bottom_field: sps.offset_for_top_to_bottom_field,
            num_ref_frames_in_pic_order_cnt_cycle: sps.num_ref_frames_in_pic_order_cnt_cycle,
            offset_for_ref_frame: sps
                .offset_for_ref_frame
                .iter()
                .take(usize::from(sps.num_ref_frames_in_pic_order_cnt_cycle))
                .copied()
                .collect(),
            expected_delta_per_pic_order_cnt_cycle: sps.expected_delta_per_pic_order_cnt_cycle,
            frame_mbs_only_flag: sps.frame_mbs_only_flag,
            mb_adaptive_frame_field_flag: sps.mb_adaptive_frame_field_flag,
            direct_8x8_inference_flag: sps.direct_8x8_inference_flag,
            gaps_in_frame_num_value_allowed_flag: sps.gaps_in_frame_num_value_allowed_flag,
            entropy_coding_mode_flag: pps.entropy_coding_mode_flag,
            bottom_field_pic_order_in_frame_present_flag: pps
                .bottom_field_pic_order_in_frame_present_flag,
            weighted_pred_flag: pps.weighted_pred_flag,
            weighted_bipred_idc: pps.weighted_bipred_idc,
            num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_l1_default_active_minus1,
            deblocking_filter_control_present_flag: pps.deblocking_filter_control_present_flag,
            redundant_pic_cnt_present_flag: pps.redundant_pic_cnt_present_flag,
            constrained_intra_pred_flag: pps.constrained_intra_pred_flag,
            transform_8x8_mode_flag: pps.transform_8x8_mode_flag,
            pic_init_qp_minus26: pps.pic_init_qp_minus26,
            pic_init_qs_minus26: pps.pic_init_qs_minus26,
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
            second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset,
        }),
    }
}
