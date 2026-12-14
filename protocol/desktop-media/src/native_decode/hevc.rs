//! HEVC access-unit parsing for the native decoders. SPS/PPS/slice-header syntax is
//! delegated to `cros-codecs` 0.0.6's stateless parser with default features only (as in
//! `h264.rs`); this module maps its results onto `HevcPictureInfo` and derives the full POC
//! in `poc.rs` (the crate computes final POC only inside its reorder-oriented DPB).
//!
//! # Panic guard (the reason this module is not a thin wrapper)
//!
//! cros-codecs 0.0.6's H.265 parser indexes `data[hdr_len..]` with the 2-byte NAL header
//! length (`parser.rs` `parse_slice_header`, and the same shape in `parse_vps` /
//! `parse_sps` / `parse_pps`): a slice NAL payload shorter than its header panics there
//! (reproduced on crafted input in Phase 1). So before any cros call, [`HevcParser`]
//! pre-scans the access unit with `framing::AnnexB` and returns
//! [`ParseError::Malformed`] when *any* NAL payload is shorter than the 2-byte HEVC
//! header. It also rejects `max_sub_layers_minus1 > 6` in VPS/SPS NALs up front: the
//! parser's profile-tier-level sub-layer arrays hold 6 entries and its SPS/VPS
//! sub-layer ordering arrays 7, both indexed by that 3-bit field.
//!
//! `catch_unwind` around the cros calls would be the usual second line of defence, but
//! it is dead code here: the client workspace sets `panic = "abort"` in both
//! `[profile.dev]` and `[profile.release]` (`client/protocol/Cargo.toml`, mirrored by
//! the root workspace's release profile), so a panic in the parser aborts the process
//! instead of unwinding to a catch. The guard above plus the every-prefix fuzz test
//! (each of the 94,995 prefixes of the HEVC clip's first access unit must return, Ok or
//! Err) are the robustness evidence.
//!
//! Residual risk, stated plainly (audited against cros-codecs 0.0.6 `parser.rs`):
//! PPS tile counts are now pre-validated here — a partial PPS walk up to the tile
//! fields rejects `num_tile_columns_minus1 >= 19` / `num_tile_rows_minus1 >= 21`,
//! the points where cros indexes its `[19]`/`[21]` column-width/row-height arrays
//! (uniform and non-uniform spacing alike); PPS fields after the tile counts are
//! not walked. Palette predictor initializers `[128]` are safe by cros's own
//! bounds (SPS: `palette_max_size <= 64` plus a delta bounded by `128 - that`;
//! PPS: the count is bounded by their sum and indexed exclusively), `segment_address`
//! is bounds-checked by cros against the picture size, and the SPS long-term arrays
//! are `[32]` read under a 32 cap. The slice long-term class is guarded by a
//! count walk: cros's slice-header long-term arrays hold 16 entries (`[16]`)
//! while its reads allow `num_long_term_sps + num_long_term_pics` up to 32,
//! so a crafted slice header signalling more than 16 long-term pictures would
//! panic inside cros. Both counts are zero unless the SPS signals
//! `long_term_ref_pics_present_flag`, so when it does (and the picture is not
//! IDR, whose headers carry no long-term block) this module walks the slice
//! header prefix cros would parse — including a slice-signalled
//! `st_ref_pic_set` — and refuses the access unit only when the slice's own
//! total exceeds 16, or the count cannot be determined before cros would
//! index past its arrays (fail closed). Streams at or under 16 entries parse
//! and mirror their long-term entries normally. Arbitrary adversarial streams are outside
//! the proven envelope beyond these guards; the bundled clips and
//! Rubylight's own encodes are inside it.
//!
//! Malformed-stream abort risk: this parser runs only when a native rung that uses
//! it is enabled by the environment (`NIGHTJAR_NATIVE_DECODER=1`, opt-in; the
//! default FFmpeg path never reaches cros HEVC parsing). The workspace builds with
//! `panic = "abort"`, so any residual cros panic not covered by the guards above
//! would abort the client process instead of falling back to FFmpeg. That
//! abort-on-crafted-stream behaviour is the stated residual risk of enabling
//! the native HEVC rung; the known slice long-term `[16]` class is refused
//! before cros sees the slice (counts past 16 entries, or undeterminable
//! ones), so it can no longer abort the process.
//!
//! # What Vulkan needs that cros-codecs does not expose (Phase 2 gaps)
//!
//! Mirrored here: the full `ProfileTierLevel`, SPS/PPS scalars, scaling lists, SPS
//! short-term/long-term sets, slice-header fields (RPS indices, long-term entries,
//! collocated picture, QP deltas, deblocking, entry points, pred-weight table),
//! per-slice `segment_address` + header extent accounting, and the resolved
//! sub-layer `max_dec_pic_buffering_minus1` for the picture's temporal id.
//! Not exposed by cros (or deliberately not mirrored), so a `vk_decode` builder must
//! construct or refuse them:
//!
//! - Resolved reference picture lists (RefPicList0/1 entries as DPB slots/POCs):
//!   cros gives RPS deltas + used-by flags, list-modification entries, active counts
//!   and the collocated index; list construction is the DPB's job (as for H.264).
//! - The full POC MSB: derived in `poc.rs` from `slice_pic_order_cnt_lsb` with the
//!   simplified `PrevTid0Pic` handling documented there.
//! - `num_padding_bytes` and the exact slice-data feed offset: not exposed; the
//!   `header_bit_size` + emulation-prevention accounting in `HevcSliceInfo` is what
//!   Phase 2 recomputes the offset from (same as H.264 `SliceInfo`).
//! - HRD parameter sets (VPS/VUI): parsed by cros, only the present flags mirrored.
//! - Multilayer / 3D SPS/PPS extensions: cros rejects them with an error, which this
//!   module surfaces as `Malformed`.
//! - SCC palette predictor initializers (SPS and PPS): mirrored from cros
//!   (`[[u32; 128]; 3]` / `[[u8; 128]; 3]`) into the SCC extension structs, so
//!   session builders hand the signalled entries to the driver instead of
//!   refusing palette streams.
//! - VPS layer sets and VPS HRD: not mirrored (only the buffering/reorder arrays
//!   and the profile-tier-level in `HevcVpsParams` — cros exposes and parses
//!   the VPS PTL, and it is mirrored independently of the SPS PTL); slice
//!   long-term arrays are cros's 16-entry ones, where the std slice header
//!   carries 32 — slices signalling more than 16 entries (or an
//!   undeterminable count) are refused before cros slice parsing, while
//!   counts at or under 16 mirror normally (see the residual-risk note).

use std::io::Cursor;

use cros_codecs::codec::h265::parser::{
    Nalu, NaluType, Parser as CrosParser, Pps as CrosPps, SliceHeader as CrosSliceHeader,
    SliceType as CrosSliceType, Sps as CrosSps, Vps as CrosVps,
};

use super::framing;
use super::hdr;
use super::poc::HevcPocState;
use super::types::{
    Codec, HevcParams, HevcPictureInfo, HevcPpsRangeExtension, HevcPpsSccExtension,
    HevcPredWeightTable, HevcProfileTierLevel, HevcRefPicListModification, HevcScalingLists,
    HevcShortTermRefPicSet, HevcSliceInfo, HevcSpsRangeExtension, HevcSpsSccExtension,
    HevcVpsParams, HevcVuiParams, ParseError, SliceKind,
};

/// Upper bound on slice segments per picture accepted in one access unit (as `h264.rs`).
const MAX_SLICES_PER_PICTURE: usize = 4096;

/// The LSB of long-term entry `index` for `info`: for an SPS-indexed entry
/// (`index < num_long_term_sps`) the SPS array value at `lt_idx_sps[index]`
/// (HEVC §7.4.8 derives `PocLsbLt` exactly there, and parser-built pictures
/// already carry the same value in `poc_lsb_lt`), falling back to the
/// picture's signalled array when the SPS index cannot be resolved.
pub(super) fn long_term_lsb_lt(info: &HevcPictureInfo, index: usize) -> i32 {
    if index < usize::from(info.num_long_term_sps)
        && let Some(&sps_idx) = info.lt_idx_sps.get(index)
        && let Some(&lsb) = info.params.lt_ref_pic_poc_lsb_sps.get(usize::from(sps_idx))
    {
        return lsb as i32;
    }
    info.poc_lsb_lt.get(index).copied().unwrap_or(0) as i32
}

/// Whether long-term entry `index` is used by the current picture: for an
/// SPS-indexed entry the SPS `used_by_curr_pic_lt_sps_flag` at
/// `lt_idx_sps[index]` (the §7.4.8 derivation source), falling back to the
/// picture's signalled array when the SPS index cannot be resolved.
pub(super) fn long_term_used(info: &HevcPictureInfo, index: usize) -> bool {
    if index < usize::from(info.num_long_term_sps)
        && let Some(&sps_idx) = info.lt_idx_sps.get(index)
        && let Some(&used) = info
            .params
            .used_by_curr_pic_lt_sps_flag
            .get(usize::from(sps_idx))
    {
        return used;
    }
    info.used_by_curr_pic_lt
        .get(index)
        .copied()
        .unwrap_or(false)
}

/// Derive the full POC when the picture identifies the long-term reference's
/// MSB cycle. The parser has already accumulated the deltas (H.265 7-52).
/// Without a cycle, match the LSB against retained pictures in the DPB.
/// A malformed cycle outside the POC range must never wrap onto a real slot.
pub(super) fn long_term_poc(info: &HevcPictureInfo, index: usize) -> Option<i32> {
    if !*info.delta_poc_msb_present_flag.get(index)? {
        return None;
    }
    let bits = u32::from(info.params.log2_max_pic_order_cnt_lsb_minus4) + 4;
    if bits > 16 {
        return None;
    }
    let cycle = i64::from(*info.delta_poc_msb_cycle_lt.get(index)?);
    let msb = i64::from(info.poc) - i64::from(info.pic_order_cnt_lsb);
    i32::try_from(msb - (cycle << bits) + i64::from(long_term_lsb_lt(info, index))).ok()
}

/// Stateful HEVC parser: parameter sets register as their NAL units are seen and stay
/// active across access units, as does the POC derivation's previous-picture anchor.
#[derive(Debug)]
pub struct HevcParser {
    cros: CrosParser,
    poc: HevcPocState,
    params: Option<HevcParams>,
    /// SPS id the cached `params` (and POC state) belong to; a change resets POC state.
    sequence_sps_id: Option<u8>,
    /// A VPS/SPS/PPS NAL was parsed since `params` was built.
    params_dirty: bool,
}

impl Default for HevcParser {
    fn default() -> Self {
        Self {
            cros: CrosParser::default(),
            poc: HevcPocState::new(),
            params: None,
            sequence_sps_id: None,
            params_dirty: false,
        }
    }
}

/// The pic-wide slice-header data `HevcPictureInfo` is built from (the first
/// independent slice segment's; dependent segments carry defaults in cros).
struct FirstSlice {
    header: CrosSliceHeader,
    nal_unit_type: u8,
    nuh_layer_id: u8,
    temporal_id_plus1: u8,
    is_idr: bool,
    is_irap: bool,
    is_reference: bool,
    pic_parameter_set_id: u8,
}

impl HevcParser {
    /// A parser with no stream state yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses one Annex-B HEVC access unit. Malformed input returns `Err` (never
    /// panics on the paths the tests exercise; see the module header for the guard
    /// design and its stated limits).
    pub fn parse_access_unit(&mut self, au: &[u8]) -> Result<HevcPictureInfo, ParseError> {
        let has_sei_or_rpu = prevalidate(au)?;
        let mut cursor = Cursor::new(au);
        let mut first: Option<FirstSlice> = None;
        let mut slices: Vec<HevcSliceInfo> = Vec::new();
        while let Ok(nalu) = Nalu::next(&mut cursor) {
            match nalu.header.type_ {
                NaluType::VpsNut => {
                    self.cros
                        .parse_vps(&nalu)
                        .map_err(|e| ParseError::Malformed(brief(e)))?;
                    self.params_dirty = true;
                }
                NaluType::SpsNut => {
                    self.cros
                        .parse_sps(&nalu)
                        .map_err(|e| ParseError::Malformed(brief(e)))?;
                    self.params_dirty = true;
                }
                NaluType::PpsNut => {
                    self.cros
                        .parse_pps(&nalu)
                        .map_err(|e| ParseError::Malformed(brief(e)))?;
                    self.params_dirty = true;
                }
                NaluType::TrailN
                | NaluType::TrailR
                | NaluType::TsaN
                | NaluType::TsaR
                | NaluType::StsaN
                | NaluType::StsaR
                | NaluType::RadlN
                | NaluType::RadlR
                | NaluType::RaslN
                | NaluType::RaslR
                | NaluType::BlaWLp
                | NaluType::BlaWRadl
                | NaluType::BlaNLp
                | NaluType::IdrWRadl
                | NaluType::IdrNLp
                | NaluType::CraNut => {
                    if slices.len() >= MAX_SLICES_PER_PICTURE {
                        return Err(ParseError::Malformed(
                            "too many slice segments in one access unit".into(),
                        ));
                    }
                    let nal_range = cros_nal_range(au, &nalu)?;
                    let nal_unit_type = nalu.header.type_ as u8;
                    let nuh_layer_id = nalu.header.nuh_layer_id;
                    let temporal_id_plus1 = nalu.header.nuh_temporal_id_plus1;
                    let is_idr = nalu.header.type_.is_idr();
                    let is_irap = nalu.header.type_.is_irap();
                    // Sub-layer non-reference NAL types (TRAIL_N et al.) are the
                    // pictures HEVC does not keep for reference.
                    let is_reference = !nalu.header.type_.is_slnr();
                    // The slice-head mini-walk (first-segment bit + pps id)
                    // drives both guards below: the long-term refusal before
                    // cros, and first-segment selection after it.
                    let slice_head = slice_first_and_pps_id(&au[nal_range.clone()], is_irap);
                    // Slice long-term panic guard (module header): never hand
                    // cros a slice signalling more long-term entries than its
                    // [16] slice arrays hold (panic=abort) — a header walk
                    // counts the slice's own entries first, so streams at or
                    // under 16 parse normally. IDR slices signal no long-term
                    // syntax at all, and a walk that cannot determine the
                    // count fails closed (refuses) rather than letting cros
                    // discover it by indexing out of bounds.
                    if slice_uses_long_term_sps(&self.cros, slice_head) && !is_idr {
                        let pps = slice_head
                            .and_then(|(_, pps_id)| u8::try_from(pps_id).ok())
                            .and_then(|pps_id| self.cros.get_pps(pps_id));
                        let exceeds = match pps {
                            Some(pps) => match slice_long_term_total(
                                &au[nal_range.clone()],
                                is_irap,
                                &pps.sps,
                                pps.dependent_slice_segments_enabled_flag,
                                pps.num_extra_slice_header_bits,
                                pps.output_flag_present_flag,
                            ) {
                                Some(total) => total > 16,
                                None => true,
                            },
                            None => false,
                        };
                        if exceeds {
                            return Err(ParseError::Malformed(
                                "HEVC slice refuses: its long-term entry count exceeds \
                                 cros-codecs' [16] slice arrays (or cannot be \
                                 determined before parsing)"
                                    .into(),
                            ));
                        }
                    }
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
                    let entry_point_offset_minus1: Vec<u32> = header
                        .entry_point_offset_minus1
                        .iter()
                        .take(usize::try_from(header.num_entry_point_offsets).unwrap_or(usize::MAX))
                        .copied()
                        .collect();
                    let entry_point_offsets =
                        cumulative_entry_point_offsets(&entry_point_offset_minus1);
                    slices.push(HevcSliceInfo {
                        nal_range,
                        segment_address: header.segment_address,
                        first_slice_segment_in_pic_flag: header.first_slice_segment_in_pic_flag,
                        dependent_slice_segment_flag: header.dependent_slice_segment_flag,
                        header_bit_size: header.header_bit_size as usize,
                        header_emulation_prevention_bytes: header.n_emulation_prevention_bytes
                            as usize,
                        entry_point_offset_minus1,
                        entry_point_offsets,
                    });
                    // Only the segment that starts the picture may supply the
                    // pic-wide header: a dependent (or merely non-first
                    // independent) segment before it carries cros defaults
                    // for POC/RPS and must never be selected.
                    let starts_picture = slice_head.is_some_and(|(first_flag, _)| first_flag);
                    if first.is_none() && starts_picture {
                        first = Some(FirstSlice {
                            header: slice.header.clone(),
                            nal_unit_type,
                            nuh_layer_id,
                            temporal_id_plus1,
                            is_idr,
                            is_irap,
                            is_reference,
                            pic_parameter_set_id: header.pic_parameter_set_id,
                        });
                    }
                }
                _ => {}
            }
        }
        let first = match first {
            Some(first) => first,
            None if slices.is_empty() => return Err(ParseError::NoVclNal),
            None => {
                return Err(ParseError::Malformed(
                    "HEVC access unit has slice segments but none starts the \
                     picture (no first_slice_segment_in_pic_flag segment)"
                        .into(),
                ));
            }
        };
        let params = self.active_params(first.pic_parameter_set_id)?;
        let temporal_id = first.temporal_id_plus1.saturating_sub(1);
        let header = &first.header;
        let slice_type_raw = header.type_ as u8;
        let slice_type = match header.type_ {
            CrosSliceType::B => SliceKind::B,
            CrosSliceType::P => SliceKind::P,
            CrosSliceType::I => SliceKind::I,
        };
        let poc = self.poc.compute(
            params.log2_max_pic_order_cnt_lsb_minus4,
            if first.is_idr {
                None
            } else {
                Some(u32::from(header.pic_order_cnt_lsb))
            },
            temporal_id,
            first.is_idr,
        );
        // The current picture's RPS: the SPS set it names, or the set signalled
        // directly in the slice header (cros leaves the header copy unresolved
        // when the SPS flag is set, so the SPS copy is the resolved one either way).
        let mut rps = if header.short_term_ref_pic_set_sps_flag {
            params
                .short_term_ref_pic_sets
                .get(usize::from(header.short_term_ref_pic_set_idx))
                .cloned()
                .unwrap_or_default()
        } else {
            map_rps(&header.short_term_ref_pic_set)
        };
        if !header.short_term_ref_pic_set_sps_flag && rps.inter_ref_pic_set_prediction_flag {
            // Reconstruct the per-reference flags against the referenced SPS
            // set (cros resolved the deltas but dropped the bits; see
            // `reconstruct_inter_prediction_flags`). cros already validated
            // the reference index while parsing this header, so a missing
            // mirror here is an internal inconsistency, refused visibly.
            let ref_idx = u32::from(header.curr_rps_idx)
                .checked_sub(u32::from(rps.delta_idx_minus1) + 1)
                .ok_or_else(|| {
                    ParseError::Malformed(
                        "HEVC slice-signalled inter-predicted RPS references a set \
                         before the first SPS set"
                            .into(),
                    )
                })?;
            let reference = usize::try_from(ref_idx)
                .ok()
                .and_then(|index| params.short_term_ref_pic_sets.get(index))
                .cloned()
                .ok_or_else(|| {
                    ParseError::Malformed(
                        "HEVC slice-signalled inter-predicted RPS references a missing \
                         SPS short-term set"
                            .into(),
                    )
                })?;
            reconstruct_inter_prediction_flags(&mut rps, &reference)?;
        }
        let short_term_ref_poc_deltas: Vec<i32> = rps
            .delta_poc_s0
            .iter()
            .chain(rps.delta_poc_s1.iter())
            .copied()
            .collect();
        let rps_num_used_by_curr_pic_s0 =
            rps.used_by_curr_pic_s0.iter().filter(|&&used| used).count() as u32;
        let rps_num_used_by_curr_pic_s1 =
            rps.used_by_curr_pic_s1.iter().filter(|&&used| used).count() as u32;
        let num_long_term = usize::from(header.num_long_term_sps + header.num_long_term_pics);
        let sublayer = sublayer_index(&params, temporal_id);
        // Slice-signalled RPS accounting for DXVA (see the fields in
        // `types.rs`): cros measured `st_rps_bits` as the bit-consumption
        // delta around its `st_ref_pic_set` parse (emulation-prevention
        // bytes excluded), which is exactly the RBSP bit count the DXVA
        // driver needs, so the measured count stays authoritative even
        // though the per-entry `use_delta_flag` bits are now reconstructed
        // into the mirror above. The referenced
        // set's count follows FFmpeg's `ff_hevc_decode_short_term_rps`:
        // only the predicted branch assigns it, from the SPS set at
        // `StRpsIdx - (delta_idx_minus1 + 1)` (for a slice,
        // `StRpsIdx == CurrRpsIdx == num_short_term_ref_pic_sets`, so the
        // index always lands in the SPS sets); the explicit branch
        // leaves it 0. IDR pictures signal no RPS syntax at all, and SPS
        // sets signal none in the slice header, so both stay `None`.
        let slice_signalled = !first.is_idr && !header.short_term_ref_pic_set_sps_flag;
        let slice_rps_bit_length = slice_signalled.then_some(header.st_rps_bits);
        let slice_rps_ref_delta_count = if !slice_signalled {
            None
        } else if header
            .short_term_ref_pic_set
            .inter_ref_pic_set_prediction_flag
        {
            let ref_rps_idx = u32::from(header.curr_rps_idx)
                .checked_sub(u32::from(header.short_term_ref_pic_set.delta_idx_minus1) + 1);
            ref_rps_idx
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| params.short_term_ref_pic_sets.get(index))
                .map(|set| set.num_delta_pocs)
        } else {
            Some(0)
        };
        Ok(HevcPictureInfo {
            codec: Codec::Hevc,
            params: params.clone(),
            poc,
            pic_order_cnt_lsb: u32::from(header.pic_order_cnt_lsb),
            poc_lsb_present: !first.is_idr,
            nal_unit_type: first.nal_unit_type,
            nuh_layer_id: first.nuh_layer_id,
            temporal_id_plus1: first.temporal_id_plus1,
            slice_type,
            slice_type_raw,
            is_idr: first.is_idr,
            is_irap: first.is_irap,
            is_reference: first.is_reference,
            first_slice_segment_in_pic_flag: header.first_slice_segment_in_pic_flag,
            dependent_slice_segment_flag: header.dependent_slice_segment_flag,
            no_output_of_prior_pics_flag: header.no_output_of_prior_pics_flag,
            pic_output_flag: header.pic_output_flag,
            colour_plane_id: header.colour_plane_id,
            short_term_ref_pic_set_sps_flag: header.short_term_ref_pic_set_sps_flag,
            short_term_ref_pic_set_idx: header.short_term_ref_pic_set_idx,
            curr_rps_idx: header.curr_rps_idx,
            slice_rps_bit_length,
            slice_rps_ref_delta_count,
            short_term_ref_pic_set: rps.clone(),
            short_term_ref_poc_deltas,
            rps_num_used_by_curr_pic_s0,
            rps_num_used_by_curr_pic_s1,
            num_pic_total_curr: header.num_pic_total_curr,
            num_long_term_sps: header.num_long_term_sps,
            num_long_term_pics: header.num_long_term_pics,
            lt_idx_sps: header
                .lt_idx_sps
                .iter()
                .take(num_long_term)
                .copied()
                .collect(),
            poc_lsb_lt: header
                .poc_lsb_lt
                .iter()
                .take(num_long_term)
                .copied()
                .collect(),
            used_by_curr_pic_lt: header
                .used_by_curr_pic_lt
                .iter()
                .take(num_long_term)
                .copied()
                .collect(),
            delta_poc_msb_present_flag: header
                .delta_poc_msb_present_flag
                .iter()
                .take(num_long_term)
                .copied()
                .collect(),
            delta_poc_msb_cycle_lt: header
                .delta_poc_msb_cycle_lt
                .iter()
                .take(num_long_term)
                .copied()
                .collect(),
            temporal_mvp_enabled_flag: header.temporal_mvp_enabled_flag,
            sao_luma_flag: header.sao_luma_flag,
            sao_chroma_flag: header.sao_chroma_flag,
            num_ref_idx_active_override_flag: header.num_ref_idx_active_override_flag,
            num_ref_idx_l0_active_minus1: header.num_ref_idx_l0_active_minus1,
            num_ref_idx_l1_active_minus1: header.num_ref_idx_l1_active_minus1,
            ref_pic_list_modification: HevcRefPicListModification {
                ref_pic_list_modification_flag_l0: header
                    .ref_pic_list_modification
                    .ref_pic_list_modification_flag_l0,
                list_entry_l0: header.ref_pic_list_modification.list_entry_l0.clone(),
                ref_pic_list_modification_flag_l1: header
                    .ref_pic_list_modification
                    .ref_pic_list_modification_flag_l1,
                list_entry_l1: header.ref_pic_list_modification.list_entry_l1.clone(),
            },
            mvd_l1_zero_flag: header.mvd_l1_zero_flag,
            cabac_init_flag: header.cabac_init_flag,
            collocated_from_l0_flag: header.collocated_from_l0_flag,
            collocated_ref_idx: header.collocated_ref_idx,
            pred_weight_table: pred_weight_table(&params, slice_type, &header.pred_weight_table),
            five_minus_max_num_merge_cand: header.five_minus_max_num_merge_cand,
            use_integer_mv_flag: header.use_integer_mv_flag,
            slice_qp_delta: header.qp_delta,
            slice_cb_qp_offset: header.cb_qp_offset,
            slice_cr_qp_offset: header.cr_qp_offset,
            slice_act_y_qp_offset: header.slice_act_y_qp_offset,
            slice_act_cb_qp_offset: header.slice_act_cb_qp_offset,
            slice_act_cr_qp_offset: header.slice_act_cr_qp_offset,
            cu_chroma_qp_offset_enabled_flag: header.cu_chroma_qp_offset_enabled_flag,
            deblocking_filter_override_flag: header.deblocking_filter_override_flag,
            deblocking_filter_disabled_flag: header.deblocking_filter_disabled_flag,
            beta_offset_div2: header.beta_offset_div2,
            tc_offset_div2: header.tc_offset_div2,
            loop_filter_across_slices_enabled_flag: header.loop_filter_across_slices_enabled_flag,
            num_entry_point_offsets: header.num_entry_point_offsets,
            offset_len_minus1: header.offset_len_minus1,
            entry_point_offset_minus1: header
                .entry_point_offset_minus1
                .iter()
                .take(usize::try_from(header.num_entry_point_offsets).unwrap_or(usize::MAX))
                .copied()
                .collect(),
            max_dec_pic_buffering_minus1: u32::from(params.max_dec_pic_buffering_minus1[sublayer]),
            max_num_reorder_pics: u32::from(params.max_num_reorder_pics[sublayer]),
            max_latency_increase_plus1: u32::from(params.max_latency_increase_plus1[sublayer]),
            slices,
            sei: if has_sei_or_rpu {
                hdr::sei_metadata(Codec::Hevc, au)
            } else {
                Default::default()
            },
        })
    }

    /// The cached session parameters for `pps_id`, rebuilding from the registered
    /// SPS/PPS when a parameter set arrived (or a different PPS is now in use). A new
    /// SPS id starts a new sequence, which resets POC state before the picture that
    /// uses it is derived (as in `h264.rs`).
    fn active_params(&mut self, pps_id: u8) -> Result<HevcParams, ParseError> {
        let stale = self.params_dirty || self.params.as_ref().is_none_or(|p| p.pps_id != pps_id);
        if !stale {
            return Ok(self.params.as_ref().expect("checked above").clone());
        }
        let pps = self
            .cros
            .get_pps(pps_id)
            .ok_or(ParseError::MissingParameterSets)?;
        let params = build_params(&pps.sps, pps)?;
        if self.sequence_sps_id != Some(params.sps_id) {
            self.poc.reset();
            self.sequence_sps_id = Some(params.sps_id);
        }
        self.params = Some(params.clone());
        self.params_dirty = false;
        Ok(params)
    }
}

/// The pre-validation scan: every NAL in the unit must carry a full 2-byte header,
/// VPS/SPS `max_sub_layers_minus1` must fit the parser's fixed sub-layer arrays, and
/// a PPS's tile counts must fit cros's `[19]`/`[21]` tile-width/height arrays.
/// Returns whether any prefix-SEI (type 39) or Dolby Vision RPU (type 62) NAL exists so
/// the caller can skip the HDR SEI scan on normal SDR frames.
/// Runs before any cros call on this access unit (see the module header).
fn prevalidate(au: &[u8]) -> Result<bool, ParseError> {
    let mut has_sei_or_rpu = false;
    for unit in framing::nal_units(au) {
        if unit.payload.len() < 2 {
            return Err(ParseError::Malformed(
                "HEVC NAL unit shorter than its 2-byte header".into(),
            ));
        }
        if matches!(framing::hevc_nal_type(unit.payload), Some(39 | 62)) {
            has_sei_or_rpu = true;
        }
        validate_sub_layer_count(unit.payload)?;
        validate_pps_tile_counts(unit.payload)?;
    }
    Ok(has_sei_or_rpu)
}

/// `max_sub_layers_minus1` is the 3-bit field right after the VPS id (SPS: bits 4..7
/// of the first RBSP byte; VPS: bits 12..15, after base-layer flags and
/// `max_layers_minus1`). Only the first two RBSP bytes are read, with emulation
/// prevention removed; too-short payloads pass through so the parser returns its
/// own truncated-stream error instead.
fn validate_sub_layer_count(payload: &[u8]) -> Result<(), ParseError> {
    let Some(nal_type) = framing::hevc_nal_type(payload) else {
        return Ok(());
    };
    let is_sps = match nal_type {
        32 => false, // VPS_NUT
        33 => true,  // SPS_NUT
        _ => return Ok(()),
    };
    let mut rbsp = [0u8; 2];
    let mut got = 0usize;
    let mut zeros = 0u8;
    for &byte in payload.get(2..).unwrap_or(&[]) {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        rbsp[got] = byte;
        got += 1;
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
        if got == rbsp.len() {
            break;
        }
    }
    // SPS needs only the first byte; VPS needs both.
    if got == 0 || (!is_sps && got < 2) {
        return Ok(());
    }
    let value = if is_sps {
        (rbsp[0] >> 1) & 0x7
    } else {
        (rbsp[1] >> 1) & 0x7
    };
    if value > 6 {
        return Err(ParseError::Malformed(
            "HEVC max_sub_layers_minus1 exceeds the parser's sub-layer arrays".into(),
        ));
    }
    Ok(())
}

/// Minimal RBSP bit reader for the PPS tile-count pre-scan below: emulation prevention
/// is stripped up front, and every read returns `None` past the end of the RBSP (the
/// caller then passes the NAL through so cros returns its own truncated-stream error).
/// Streams bits on demand past the 2-byte NAL header while stripping `00 00 03`
/// emulation-prevention bytes, avoiding whole-slice heap allocation and full-payload scans.
struct RbspBits<'a> {
    bytes: &'a [u8],
    pos: usize,
    zeros: u8,
    cur: u8,
    bits_left: u8,
}

impl<'a> RbspBits<'a> {
    fn new(payload: &'a [u8]) -> Self {
        Self {
            bytes: payload.get(2..).unwrap_or(&[]),
            pos: 0,
            zeros: 0,
            cur: 0,
            bits_left: 0,
        }
    }

    fn next_rbsp_byte(&mut self) -> Option<u8> {
        while self.pos < self.bytes.len() {
            let byte = self.bytes[self.pos];
            self.pos += 1;
            if self.zeros >= 2 && byte == 3 {
                self.zeros = 0;
                continue;
            }
            self.zeros = if byte == 0 {
                self.zeros.saturating_add(1)
            } else {
                0
            };
            return Some(byte);
        }
        None
    }

    fn bit(&mut self) -> Option<u32> {
        if self.bits_left == 0 {
            self.cur = self.next_rbsp_byte()?;
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        Some(u32::from((self.cur >> self.bits_left) & 1))
    }

    fn bits(&mut self, count: usize) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Some(value)
    }

    /// Unsigned Exp-Golomb. An overlong code (more than 31 leading zeros) saturates to
    /// `u32::MAX` after consuming its suffix bits, so a tile count read through it is
    /// refused by the bounds check instead of wrapping into range.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0usize;
        loop {
            if self.bit()? == 1 {
                break;
            }
            zeros += 1;
            if zeros > 31 {
                let _ = self.bits(zeros)?;
                return Some(u32::MAX);
            }
        }
        if zeros == 0 {
            return Some(0);
        }
        let suffix = self.bits(zeros)?;
        let value = ((1u64 << zeros) - 1).saturating_add(u64::from(suffix));
        Some(value.min(u64::from(u32::MAX)) as u32)
    }

    /// Signed Exp-Golomb: only the bit consumption matters to the walker (the parsed
    /// value is never used), and `se(v)` consumes exactly one `ue` code.
    fn se(&mut self) -> Option<i32> {
        self.ue()?;
        Some(0)
    }
}

/// The `(num_tile_columns_minus1, num_tile_rows_minus1)` a PPS signals, read by a
/// partial walk that stops at the tile fields (HEVC §7.4.7 syntax up to
/// `tiles_enabled_flag`, mirroring cros's `parse_pps` order). `None` when the PPS does
/// not enable tiles or the RBSP ends first — both pass through to cros's own handling.
fn pps_tile_counts(payload: &[u8]) -> Option<(u32, u32)> {
    let mut r = RbspBits::new(payload);
    r.ue()?; // pic_parameter_set_id
    r.ue()?; // seq_parameter_set_id
    r.bit()?; // dependent_slice_segments_enabled_flag
    r.bit()?; // output_flag_present_flag
    r.bits(3)?; // num_extra_slice_header_bits
    r.bit()?; // sign_data_hiding_enabled_flag
    r.bit()?; // cabac_init_present_flag
    r.ue()?; // num_ref_idx_l0_default_active_minus1
    r.ue()?; // num_ref_idx_l1_default_active_minus1
    r.se()?; // init_qp_minus26
    r.bit()?; // constrained_intra_pred_flag
    r.bit()?; // transform_skip_enabled_flag
    if r.bit()? == 1 {
        r.ue()?; // diff_cu_qp_delta_depth
    }
    r.se()?; // cb_qp_offset
    r.se()?; // cr_qp_offset
    r.bit()?; // slice_chroma_qp_offsets_present_flag
    r.bit()?; // weighted_pred_flag
    r.bit()?; // weighted_bipred_flag
    r.bit()?; // transquant_bypass_enabled_flag
    if r.bit()? == 0 {
        return None; // tiles_enabled_flag clear: no tile fields follow
    }
    r.bit()?; // entropy_coding_sync_enabled_flag
    let columns = r.ue()?;
    let rows = r.ue()?;
    Some((columns, rows))
}

/// cros indexes `column_width_minus1[num_tile_columns_minus1]` (19 entries) and
/// `row_height_minus1[num_tile_rows_minus1]` (21 entries) while parsing a PPS —
/// in both the uniform-spacing loop (`j < num_tile_columns_minus1 + 1`) and the
/// non-uniform one — so a count at or past the array length panics there. Reject
/// those counts up front; a PPS whose RBSP ends before the tile fields passes
/// through so the parser returns its own truncated-stream error instead.
fn validate_pps_tile_counts(payload: &[u8]) -> Result<(), ParseError> {
    if framing::hevc_nal_type(payload) != Some(34) {
        return Ok(()); // PPS_NUT only
    }
    if let Some((columns, rows)) = pps_tile_counts(payload)
        && (columns >= 19 || rows >= 21)
    {
        return Err(ParseError::Malformed(format!(
            "HEVC PPS tile counts ({columns} columns, {rows} rows) exceed the parser's \
             tile-width/height arrays [19]/[21]"
        )));
    }
    Ok(())
}

/// The `(first_slice_segment_in_pic_flag, pic_parameter_set_id)` a slice
/// segment header signals, read by the smallest possible walk (HEVC §7.3.6
/// order, mirroring cros's `parse_slice_header` head):
/// `first_slice_segment_in_pic_flag`, then `no_output_of_prior_pics_flag` for
/// IRAP pictures, then the ue(v) id. `None` when the RBSP ends first — the
/// caller then passes the NAL through so cros returns its own
/// truncated-stream error.
fn slice_first_and_pps_id(payload: &[u8], is_irap: bool) -> Option<(bool, u32)> {
    let mut r = RbspBits::new(payload);
    let first = r.bit()? == 1; // first_slice_segment_in_pic_flag
    if is_irap {
        r.bit()?; // no_output_of_prior_pics_flag
    }
    Some((first, r.ue()?))
}

/// Whether the slice segment with this mini-walk head belongs to an SPS
/// signalling `long_term_ref_pics_present_flag` (resolvable only once its PPS
/// was parsed, which the access-unit loop guarantees for slices after the
/// parameter sets). Both slice long-term counts are zero without that flag,
/// so this is the cheap exact pre-check for cros's `[16]` slice long-term
/// panic class.
fn slice_uses_long_term_sps(cros: &CrosParser, head: Option<(bool, u32)>) -> bool {
    let Some((_, pps_id)) = head else {
        return false;
    };
    let Ok(pps_id) = u8::try_from(pps_id) else {
        return false;
    };
    cros.get_pps(pps_id)
        .is_some_and(|pps| pps.sps.long_term_ref_pics_present_flag)
}

/// `ceil(log2(value))` for `value >= 1` (0 otherwise): the fixed-width field
/// sizes cros derives from counts via `(value as f64).log2().ceil()`
/// (`segment_address`, the SPS RPS index), computed without floats.
fn ceil_log2(value: u32) -> usize {
    if value <= 1 {
        0
    } else {
        (32 - (value - 1).leading_zeros()) as usize
    }
}

/// Walks a slice-signalled `st_ref_pic_set( )` exactly as cros's
/// `parse_short_term_ref_pic_set` consumes it (the bit counts only, for the
/// long-term walk below): the inter-prediction branch reads one flag pair
/// per referenced position, the explicit branch one Exp-Golomb delta and one
/// used bit per entry. `None` when the RBSP ends first or the referenced set
/// cannot be resolved — the caller fails closed.
fn walk_slice_st_ref_pic_set(r: &mut RbspBits<'_>, sps: &CrosSps, st_rps_idx: u32) -> Option<()> {
    let inter = if st_rps_idx != 0 {
        r.bit()? == 1
    } else {
        false
    };
    if inter {
        let mut delta_idx_minus1 = 0u32;
        if st_rps_idx == u32::from(sps.num_short_term_ref_pic_sets) {
            delta_idx_minus1 = r.ue()?;
        }
        r.bit()?; // delta_rps_sign
        r.ue()?; // abs_delta_rps_minus1
        let ref_idx = st_rps_idx.checked_sub(delta_idx_minus1.checked_add(1)?)? as usize;
        let reference = sps.short_term_ref_pic_set.get(ref_idx)?;
        for _ in 0..=reference.num_delta_pocs {
            let used = r.bit()? == 1;
            if !used {
                r.bit()?; // use_delta_flag
            }
        }
    } else {
        let num_negative = r.ue()?;
        let num_positive = r.ue()?;
        for _ in 0..num_negative {
            r.ue()?;
            r.bit()?;
        }
        for _ in 0..num_positive {
            r.ue()?;
            r.bit()?;
        }
    }
    Some(())
}

/// The total long-term entry count (`num_long_term_sps + num_long_term_pics`)
/// a slice segment header signals, walked with the smallest syntax prefix
/// that reaches the counts (HEVC §7.3.6 order, mirroring cros's
/// `parse_slice_header` up to its long-term block): returns `Some(total)` —
/// 0 for dependent segments and for SPSs without long-term pictures, whose
/// headers cros parses without touching the `[16]` arrays — and `None` when
/// the walk cannot determine the count (truncated RBSP, unresolvable
/// referenced RPS). IDR pictures never reach this walk (their headers carry
/// no long-term block; the caller skips them).
fn slice_long_term_total(
    payload: &[u8],
    is_irap: bool,
    sps: &CrosSps,
    dependent_enabled: bool,
    num_extra_slice_header_bits: u8,
    output_flag_present: bool,
) -> Option<u32> {
    let mut r = RbspBits::new(payload);
    let first = r.bit()? == 1; // first_slice_segment_in_pic_flag
    if is_irap {
        r.bit()?; // no_output_of_prior_pics_flag
    }
    r.ue()?; // pic_parameter_set_id (the caller resolved the PPS from it)
    let mut dependent = false;
    if !first {
        if dependent_enabled {
            dependent = r.bit()? == 1; // dependent_slice_segment_flag
        }
        r.bits(ceil_log2(sps.pic_size_in_ctbs_y))?; // segment_address
    }
    if dependent {
        return Some(0);
    }
    r.bits(usize::from(num_extra_slice_header_bits))?;
    r.ue()?; // slice_type
    if output_flag_present {
        r.bit()?; // pic_output_flag
    }
    if sps.separate_colour_plane_flag {
        r.bits(2)?; // colour_plane_id
    }
    r.bits(usize::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4)?; // slice_pic_order_cnt_lsb
    let sps_flag = r.bit()? == 1; // short_term_ref_pic_set_sps_flag
    if !sps_flag {
        walk_slice_st_ref_pic_set(&mut r, sps, u32::from(sps.num_short_term_ref_pic_sets))?;
    } else if sps.num_short_term_ref_pic_sets > 1 {
        r.bits(ceil_log2(u32::from(sps.num_short_term_ref_pic_sets)))?;
    }
    if !sps.long_term_ref_pics_present_flag {
        return Some(0);
    }
    let num_long_term_sps = if sps.num_long_term_ref_pics_sps > 0 {
        r.ue()?
    } else {
        0
    };
    let num_long_term_pics = r.ue()?;
    num_long_term_sps.checked_add(num_long_term_pics)
}

/// Display size from coded size minus conformance crops, with checked
/// arithmetic throughout. cros's `visible_rectangle()` subtracts the
/// unbounded `read_ue` conformance offsets unchecked (panic in debug, wrap
/// to huge dimensions in release on a crafted SPS), and this module never
/// calls it: crop units follow the spec table by `chroma_array_type`
/// (mirroring cros's constants), and any overflow, underflow or zero result
/// is a typed `Malformed` refusal instead.
fn display_size(
    coded_width: u32,
    coded_height: u32,
    chroma_array_type: u8,
    conf_win_left_offset: u32,
    conf_win_right_offset: u32,
    conf_win_top_offset: u32,
    conf_win_bottom_offset: u32,
) -> Result<(u32, u32), ParseError> {
    const SUB_WIDTH_C: [u32; 5] = [1, 2, 2, 1, 1];
    const SUB_HEIGHT_C: [u32; 5] = [1, 2, 1, 1, 1];
    let refuse = |why: &str| {
        ParseError::Malformed(format!(
            "HEVC conformance window refuses: {why} (coded {coded_width}x{coded_height}, \
             chroma_array_type {chroma_array_type}, offsets left {conf_win_left_offset} \
             right {conf_win_right_offset} top {conf_win_top_offset} \
             bottom {conf_win_bottom_offset})"
        ))
    };
    let unit_x = SUB_WIDTH_C
        .get(usize::from(chroma_array_type))
        .copied()
        .ok_or_else(|| refuse("chroma_array_type has no crop-unit entry"))?;
    let unit_y = SUB_HEIGHT_C
        .get(usize::from(chroma_array_type))
        .copied()
        .ok_or_else(|| refuse("chroma_array_type has no crop-unit entry"))?;
    let crop = |unit: u32, first: u32, second: u32| -> Option<u32> {
        unit.checked_mul(first).and_then(|value| {
            unit.checked_mul(second)
                .and_then(|other| value.checked_add(other))
        })
    };
    let horizontal = crop(unit_x, conf_win_left_offset, conf_win_right_offset)
        .ok_or_else(|| refuse("horizontal crop overflows"))?;
    let vertical = crop(unit_y, conf_win_top_offset, conf_win_bottom_offset)
        .ok_or_else(|| refuse("vertical crop overflows"))?;
    let width = coded_width
        .checked_sub(horizontal)
        .filter(|&value| value > 0)
        .ok_or_else(|| refuse("horizontal crop consumes the coded width"))?;
    let height = coded_height
        .checked_sub(vertical)
        .filter(|&value| value > 0)
        .ok_or_else(|| refuse("vertical crop consumes the coded height"))?;
    Ok((width, height))
}

/// The sub-layer ordering slot for a picture: its temporal id when the SPS signals
/// per-sub-layer values, else the highest slot (whose values then apply to every
/// sub-layer). Clamped to the arrays the parser stored.
fn sublayer_index(params: &HevcParams, temporal_id: u8) -> usize {
    let index = if params.sub_layer_ordering_info_present_flag {
        temporal_id.min(params.max_sub_layers_minus1)
    } else {
        params.max_sub_layers_minus1
    };
    usize::from(index.min(6))
}

/// The pred-weight table, present only when weighted prediction applies to this
/// slice type (the same condition cros uses to parse it).
fn pred_weight_table(
    params: &HevcParams,
    slice_type: SliceKind,
    table: &cros_codecs::codec::h265::parser::PredWeightTable,
) -> Option<HevcPredWeightTable> {
    let applies = (params.weighted_pred_flag && slice_type == SliceKind::P)
        || (params.weighted_bipred_flag && slice_type == SliceKind::B);
    applies.then_some(HevcPredWeightTable {
        luma_log2_weight_denom: table.luma_log2_weight_denom,
        delta_chroma_log2_weight_denom: table.delta_chroma_log2_weight_denom,
        chroma_log2_weight_denom: table.chroma_log2_weight_denom,
        luma_weight_l0_flag: table.luma_weight_l0_flag,
        chroma_weight_l0_flag: table.chroma_weight_l0_flag,
        delta_luma_weight_l0: table.delta_luma_weight_l0,
        luma_offset_l0: table.luma_offset_l0,
        delta_chroma_weight_l0: table.delta_chroma_weight_l0,
        delta_chroma_offset_l0: table.delta_chroma_offset_l0,
        luma_weight_l1_flag: table.luma_weight_l1_flag,
        chroma_weight_l1_flag: table.chroma_weight_l1_flag,
        delta_luma_weight_l1: table.delta_luma_weight_l1,
        luma_offset_l1: table.luma_offset_l1,
        delta_chroma_weight_l1: table.delta_chroma_weight_l1,
        delta_chroma_offset_l1: table.delta_chroma_offset_l1,
    })
}

/// Cumulative entry-point positions from the signalled
/// `entry_point_offset_minus1[i]` values: each value plus 1 is subset `i`'s
/// size in bytes (HEVC slice-segment-header semantics; cros-codecs exposes the
/// raw signalled values), so the offset of subset `i + 1` relative to the
/// slice data start is the prefix sum through `i`. Saturating arithmetic keeps
/// the result monotonic for a crafted maximal (32-bit) signalled value instead
/// of wrapping.
fn cumulative_entry_point_offsets(entry_point_offset_minus1: &[u32]) -> Vec<u32> {
    let mut total = 0u32;
    let mut offsets = Vec::with_capacity(entry_point_offset_minus1.len());
    for &minus1 in entry_point_offset_minus1 {
        total = total.saturating_add(minus1.saturating_add(1));
        offsets.push(total);
    }
    offsets
}

/// Trims a cros-codecs error string to a bounded message for `ParseError::Malformed`.
fn brief(error: String) -> String {
    error.chars().take(160).collect()
}

/// The NAL payload's range in AU coordinates (as `h264.rs`'s helper).
fn cros_nal_range(
    au: &[u8],
    nalu: &cros_codecs::codec::h265::parser::Nalu<'_>,
) -> Result<std::ops::Range<usize>, ParseError> {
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

fn map_rps(rps: &cros_codecs::codec::h265::parser::ShortTermRefPicSet) -> HevcShortTermRefPicSet {
    let negative = usize::from(rps.num_negative_pics);
    let positive = usize::from(rps.num_positive_pics);
    HevcShortTermRefPicSet {
        inter_ref_pic_set_prediction_flag: rps.inter_ref_pic_set_prediction_flag,
        delta_idx_minus1: rps.delta_idx_minus1,
        delta_rps_sign: rps.delta_rps_sign,
        abs_delta_rps_minus1: rps.abs_delta_rps_minus1,
        num_negative_pics: rps.num_negative_pics,
        num_positive_pics: rps.num_positive_pics,
        used_by_curr_pic_s0: rps
            .used_by_curr_pic_s0
            .iter()
            .take(negative)
            .copied()
            .collect(),
        used_by_curr_pic_s1: rps
            .used_by_curr_pic_s1
            .iter()
            .take(positive)
            .copied()
            .collect(),
        delta_poc_s0: rps.delta_poc_s0.iter().take(negative).copied().collect(),
        delta_poc_s1: rps.delta_poc_s1.iter().take(positive).copied().collect(),
        num_delta_pocs: rps.num_delta_pocs,
        // The inter-predicted per-reference flags are reconstructed against
        // the referenced set by `reconstruct_inter_prediction_flags` (cros
        // discards the signalled bits); they stay empty here and for
        // explicit sets.
        used_by_curr_pic_flag: Vec::new(),
        use_delta_flag: Vec::new(),
    }
}

/// Reconstructs `used_by_curr_pic_flag[j]` / `use_delta_flag[j]` (over the
/// referenced set's positions, HEVC §7.4.8) for an inter-predicted set from
/// its resolved deltas, which came from cros-codecs: cros applies the
/// derivation with local-only flags and never retains them
/// (`ShortTermRefPicSet` has no such fields), but the derivation is
/// invertible — every referenced entry (and the `deltaRps` entry itself)
/// shifts by `deltaRps`, lands in the derived set exactly when its shifted
/// delta is non-zero and `use_delta_flag[j]` is set, and carries the derived
/// entry's used-by-current bit. Entries shifted to delta 0 never land, so
/// they reconstruct as unused (which derives identically). A derived entry
/// matching no shifted referenced entry cannot have come from this
/// referenced set and refuses `Malformed` instead of guessing flags.
fn reconstruct_inter_prediction_flags(
    set: &mut HevcShortTermRefPicSet,
    reference: &HevcShortTermRefPicSet,
) -> Result<(), ParseError> {
    if !set.inter_ref_pic_set_prediction_flag {
        return Ok(());
    }
    let refuse = |why: &str| {
        ParseError::Malformed(format!(
            "HEVC inter-predicted short-term RPS refuses: {why} (referenced set has \
             {} negative / {} positive pics)",
            reference.num_negative_pics, reference.num_positive_pics
        ))
    };
    let ref_negative = usize::from(reference.num_negative_pics);
    let ref_positive = usize::from(reference.num_positive_pics);
    if reference.delta_poc_s0.len() != ref_negative
        || reference.delta_poc_s1.len() != ref_positive
        || reference.num_delta_pocs != (ref_negative + ref_positive) as u32
    {
        return Err(refuse(
            "referenced set's mirror vectors disagree with its counts",
        ));
    }
    if set.delta_poc_s0.len() != usize::from(set.num_negative_pics)
        || set.delta_poc_s1.len() != usize::from(set.num_positive_pics)
        || set.used_by_curr_pic_s0.len() != usize::from(set.num_negative_pics)
        || set.used_by_curr_pic_s1.len() != usize::from(set.num_positive_pics)
    {
        return Err(refuse(
            "derived set's mirror vectors disagree with its counts",
        ));
    }
    let delta_rps =
        (1 - 2 * i32::from(set.delta_rps_sign)) * (i32::from(set.abs_delta_rps_minus1) + 1);
    // Shifted delta per referenced position: negatives, positives, then the
    // `deltaRps` entry itself (all checked against the resolved set below).
    let mut shifted: Vec<i32> = Vec::with_capacity(ref_negative + ref_positive + 1);
    for &delta in &reference.delta_poc_s0 {
        shifted.push(
            delta
                .checked_add(delta_rps)
                .ok_or_else(|| refuse("a referenced delta shifted by deltaRps overflows"))?,
        );
    }
    for &delta in &reference.delta_poc_s1 {
        shifted.push(
            delta
                .checked_add(delta_rps)
                .ok_or_else(|| refuse("a referenced delta shifted by deltaRps overflows"))?,
        );
    }
    shifted.push(delta_rps);
    let derived_negative = set.delta_poc_s0.len();
    let mut matched = vec![false; derived_negative + set.delta_poc_s1.len()];
    let mut used_by_curr_pic_flag = vec![false; shifted.len()];
    let mut use_delta_flag = vec![false; shifted.len()];
    for (position, &value) in shifted.iter().enumerate() {
        if value == 0 {
            continue;
        }
        let (deltas, used, base) = if value < 0 {
            (&set.delta_poc_s0, &set.used_by_curr_pic_s0, 0usize)
        } else {
            (
                &set.delta_poc_s1,
                &set.used_by_curr_pic_s1,
                derived_negative,
            )
        };
        let Some(index) = deltas.iter().enumerate().find_map(|(index, &delta)| {
            (delta == value && !matched[base + index]).then_some(index)
        }) else {
            continue;
        };
        matched[base + index] = true;
        use_delta_flag[position] = true;
        used_by_curr_pic_flag[position] = used[index];
    }
    if matched.iter().any(|&seen| !seen) {
        return Err(refuse(
            "a derived entry matches no entry shifted from the referenced set",
        ));
    }
    set.used_by_curr_pic_flag = used_by_curr_pic_flag;
    set.use_delta_flag = use_delta_flag;
    Ok(())
}

fn map_scaling_lists(lists: &cros_codecs::codec::h265::parser::ScalingLists) -> HevcScalingLists {
    HevcScalingLists {
        scaling_list_dc_coef_minus8_16x16: lists.scaling_list_dc_coef_minus8_16x16,
        scaling_list_dc_coef_minus8_32x32: lists.scaling_list_dc_coef_minus8_32x32,
        scaling_list_4x4: lists.scaling_list_4x4,
        scaling_list_8x8: lists.scaling_list_8x8,
        scaling_list_16x16: lists.scaling_list_16x16,
        scaling_list_32x32: lists.scaling_list_32x32,
    }
}

fn map_profile_tier_level(
    ptl: &cros_codecs::codec::h265::parser::ProfileTierLevel,
) -> HevcProfileTierLevel {
    let mut sub_layer_level_idc = [0u32; 6];
    for (slot, level) in sub_layer_level_idc
        .iter_mut()
        .zip(ptl.sub_layer_level_idc.iter())
    {
        *slot = *level as u32;
    }
    HevcProfileTierLevel {
        general_profile_space: ptl.general_profile_space,
        general_tier_flag: ptl.general_tier_flag,
        general_profile_idc: ptl.general_profile_idc,
        general_profile_compatibility_flag: ptl.general_profile_compatibility_flag,
        general_progressive_source_flag: ptl.general_progressive_source_flag,
        general_interlaced_source_flag: ptl.general_interlaced_source_flag,
        general_non_packed_constraint_flag: ptl.general_non_packed_constraint_flag,
        general_frame_only_constraint_flag: ptl.general_frame_only_constraint_flag,
        general_max_12bit_constraint_flag: ptl.general_max_12bit_constraint_flag,
        general_max_10bit_constraint_flag: ptl.general_max_10bit_constraint_flag,
        general_max_8bit_constraint_flag: ptl.general_max_8bit_constraint_flag,
        general_max_422chroma_constraint_flag: ptl.general_max_422chroma_constraint_flag,
        general_max_420chroma_constraint_flag: ptl.general_max_420chroma_constraint_flag,
        general_max_monochrome_constraint_flag: ptl.general_max_monochrome_constraint_flag,
        general_intra_constraint_flag: ptl.general_intra_constraint_flag,
        general_lower_bit_rate_constraint_flag: ptl.general_lower_bit_rate_constraint_flag,
        general_max_14bit_constraint_flag: ptl.general_max_14bit_constraint_flag,
        general_one_picture_only_constraint_flag: ptl.general_one_picture_only_constraint_flag,
        general_inbld_flag: ptl.general_inbld_flag,
        general_level_idc: ptl.general_level_idc as u32,
        sub_layer_profile_present_flag: ptl.sub_layer_profile_present_flag,
        sub_layer_level_present_flag: ptl.sub_layer_level_present_flag,
        sub_layer_profile_space: ptl.sub_layer_profile_space,
        sub_layer_tier_flag: ptl.sub_layer_tier_flag,
        sub_layer_profile_idc: ptl.sub_layer_profile_idc,
        sub_layer_profile_compatibility_flag: ptl.sub_layer_profile_compatibility_flag,
        sub_layer_progressive_source_flag: ptl.sub_layer_progressive_source_flag,
        sub_layer_interlaced_source_flag: ptl.sub_layer_interlaced_source_flag,
        sub_layer_non_packed_constraint_flag: ptl.sub_layer_non_packed_constraint_flag,
        sub_layer_frame_only_constraint_flag: ptl.sub_layer_frame_only_constraint_flag,
        sub_layer_max_12bit_constraint_flag: ptl.sub_layer_max_12bit_constraint_flag,
        sub_layer_max_10bit_constraint_flag: ptl.sub_layer_max_10bit_constraint_flag,
        sub_layer_max_8bit_constraint_flag: ptl.sub_layer_max_8bit_constraint_flag,
        sub_layer_max_422chroma_constraint_flag: ptl.sub_layer_max_422chroma_constraint_flag,
        sub_layer_max_420chroma_constraint_flag: ptl.sub_layer_max_420chroma_constraint_flag,
        sub_layer_max_monochrome_constraint_flag: ptl.sub_layer_max_monochrome_constraint_flag,
        sub_layer_intra_constraint_flag: ptl.sub_layer_intra_constraint_flag,
        sub_layer_one_picture_only_constraint_flag: ptl.sub_layer_one_picture_only_constraint_flag,
        sub_layer_lower_bit_rate_constraint_flag: ptl.sub_layer_lower_bit_rate_constraint_flag,
        sub_layer_max_14bit_constraint_flag: ptl.sub_layer_max_14bit_constraint_flag,
        sub_layer_inbld_flag: ptl.sub_layer_inbld_flag,
        sub_layer_level_idc,
    }
}

/// Mirrors the active SPS/PPS into `HevcParams` (owned copies; the cros types stay
/// in the parser's registry).
fn build_params(sps: &CrosSps, pps: &CrosPps) -> Result<HevcParams, ParseError> {
    // Checked display size (see `display_size`): the `read_ue` conformance
    // offsets are unbounded, so cros's unchecked rectangle must not be used.
    let (display_width, display_height) = display_size(
        u32::from(sps.pic_width_in_luma_samples),
        u32::from(sps.pic_height_in_luma_samples),
        sps.chroma_array_type,
        sps.conf_win_left_offset,
        sps.conf_win_right_offset,
        sps.conf_win_top_offset,
        sps.conf_win_bottom_offset,
    )?;
    let vps = sps.vps.as_ref().map(|vps| map_vps(vps));
    let sps_range_extension = sps.range_extension_flag.then(|| {
        let ext = &sps.range_extension;
        HevcSpsRangeExtension {
            transform_skip_rotation_enabled_flag: ext.transform_skip_rotation_enabled_flag,
            transform_skip_context_enabled_flag: ext.transform_skip_context_enabled_flag,
            implicit_rdpcm_enabled_flag: ext.implicit_rdpcm_enabled_flag,
            explicit_rdpcm_enabled_flag: ext.explicit_rdpcm_enabled_flag,
            extended_precision_processing_flag: ext.extended_precision_processing_flag,
            intra_smoothing_disabled_flag: ext.intra_smoothing_disabled_flag,
            high_precision_offsets_enabled_flag: ext.high_precision_offsets_enabled_flag,
            persistent_rice_adaptation_enabled_flag: ext.persistent_rice_adaptation_enabled_flag,
            cabac_bypass_alignment_enabled_flag: ext.cabac_bypass_alignment_enabled_flag,
        }
    });
    let sps_scc_extension = sps.scc_extension_flag.then(|| {
        let ext = &sps.scc_extension;
        HevcSpsSccExtension {
            curr_pic_ref_enabled_flag: ext.curr_pic_ref_enabled_flag,
            palette_mode_enabled_flag: ext.palette_mode_enabled_flag,
            palette_max_size: ext.palette_max_size,
            delta_palette_max_predictor_size: ext.delta_palette_max_predictor_size,
            palette_predictor_initializers_present_flag: ext
                .palette_predictor_initializers_present_flag,
            num_palette_predictor_initializer_minus1: ext.num_palette_predictor_initializer_minus1,
            palette_predictor_initializer: ext.palette_predictor_initializer,
            motion_vector_resolution_control_idc: ext.motion_vector_resolution_control_idc,
            intra_boundary_filtering_disabled_flag: ext.intra_boundary_filtering_disabled_flag,
        }
    });
    let pps_range_extension = pps.range_extension_flag.then(|| {
        let ext = &pps.range_extension;
        HevcPpsRangeExtension {
            log2_max_transform_skip_block_size_minus2: ext
                .log2_max_transform_skip_block_size_minus2,
            cross_component_prediction_enabled_flag: ext.cross_component_prediction_enabled_flag,
            chroma_qp_offset_list_enabled_flag: ext.chroma_qp_offset_list_enabled_flag,
            diff_cu_chroma_qp_offset_depth: ext.diff_cu_chroma_qp_offset_depth,
            chroma_qp_offset_list_len_minus1: ext.chroma_qp_offset_list_len_minus1,
            cb_qp_offset_list: ext.cb_qp_offset_list,
            cr_qp_offset_list: ext.cr_qp_offset_list,
            log2_sao_offset_scale_luma: ext.log2_sao_offset_scale_luma,
            log2_sao_offset_scale_chroma: ext.log2_sao_offset_scale_chroma,
        }
    });
    let pps_scc_extension = pps.scc_extension_flag.then(|| {
        let ext = &pps.scc_extension;
        HevcPpsSccExtension {
            curr_pic_ref_enabled_flag: ext.curr_pic_ref_enabled_flag,
            residual_adaptive_colour_transform_enabled_flag: ext
                .residual_adaptive_colour_transform_enabled_flag,
            slice_act_qp_offsets_present_flag: ext.slice_act_qp_offsets_present_flag,
            act_y_qp_offset_plus5: ext.act_y_qp_offset_plus5,
            act_cb_qp_offset_plus5: ext.act_cb_qp_offset_plus5,
            act_cr_qp_offset_plus3: ext.act_cr_qp_offset_plus3,
            palette_predictor_initializers_present_flag: ext
                .palette_predictor_initializers_present_flag,
            num_palette_predictor_initializers: ext.num_palette_predictor_initializers,
            monochrome_palette_flag: ext.monochrome_palette_flag,
            luma_bit_depth_entry_minus8: ext.luma_bit_depth_entry_minus8,
            chroma_bit_depth_entry_minus8: ext.chroma_bit_depth_entry_minus8,
            palette_predictor_initializer: ext.palette_predictor_initializer,
        }
    });
    Ok(HevcParams {
        vps,
        video_parameter_set_id: sps.video_parameter_set_id,
        sps_id: sps.seq_parameter_set_id,
        pps_id: pps.pic_parameter_set_id,
        max_sub_layers_minus1: sps.max_sub_layers_minus1,
        temporal_id_nesting_flag: sps.temporal_id_nesting_flag,
        profile_tier_level: map_profile_tier_level(&sps.profile_tier_level),
        chroma_format_idc: sps.chroma_format_idc,
        chroma_array_type: sps.chroma_array_type,
        separate_colour_plane_flag: sps.separate_colour_plane_flag,
        coded_width: u32::from(sps.pic_width_in_luma_samples),
        coded_height: u32::from(sps.pic_height_in_luma_samples),
        display_width,
        display_height,
        conformance_window_flag: sps.conformance_window_flag,
        conf_win_left_offset: sps.conf_win_left_offset,
        conf_win_right_offset: sps.conf_win_right_offset,
        conf_win_top_offset: sps.conf_win_top_offset,
        conf_win_bottom_offset: sps.conf_win_bottom_offset,
        bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        sub_layer_ordering_info_present_flag: sps.sub_layer_ordering_info_present_flag,
        max_dec_pic_buffering_minus1: sps.max_dec_pic_buffering_minus1,
        max_num_reorder_pics: sps.max_num_reorder_pics,
        max_latency_increase_plus1: sps.max_latency_increase_plus1,
        log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
        log2_min_luma_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_luma_transform_block_size: sps
            .log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
        scaling_list_enabled_flag: sps.scaling_list_enabled_flag,
        scaling_list_data_present_flag: sps.scaling_list_data_present_flag,
        scaling_lists: map_scaling_lists(&sps.scaling_list),
        amp_enabled_flag: sps.amp_enabled_flag,
        sample_adaptive_offset_enabled_flag: sps.sample_adaptive_offset_enabled_flag,
        pcm_enabled_flag: sps.pcm_enabled_flag,
        pcm_sample_bit_depth_luma_minus1: sps.pcm_sample_bit_depth_luma_minus1,
        pcm_sample_bit_depth_chroma_minus1: sps.pcm_sample_bit_depth_chroma_minus1,
        log2_min_pcm_luma_coding_block_size_minus3: sps.log2_min_pcm_luma_coding_block_size_minus3,
        log2_diff_max_min_pcm_luma_coding_block_size: sps
            .log2_diff_max_min_pcm_luma_coding_block_size,
        pcm_loop_filter_disabled_flag: sps.pcm_loop_filter_disabled_flag,
        num_short_term_ref_pic_sets: sps.num_short_term_ref_pic_sets,
        short_term_ref_pic_sets: {
            let mut sets: Vec<HevcShortTermRefPicSet> = sps
                .short_term_ref_pic_set
                .iter()
                .take(usize::from(sps.num_short_term_ref_pic_sets))
                .map(map_rps)
                .collect();
            // Inter-predicted SPS sets reference the preceding SPS set
            // (`delta_idx_minus1` is slice-only syntax and reads 0 here):
            // reconstruct their per-reference flags against it.
            for index in 0..sets.len() {
                if !sets[index].inter_ref_pic_set_prediction_flag {
                    continue;
                }
                let ref_idx = index
                    .checked_sub(usize::from(sets[index].delta_idx_minus1) + 1)
                    .ok_or_else(|| {
                        ParseError::Malformed(
                            "HEVC SPS inter-predicted short-term RPS references a set \
                             before the first SPS set"
                                .into(),
                        )
                    })?;
                let reference = sets.get(ref_idx).cloned().ok_or_else(|| {
                    ParseError::Malformed(
                        "HEVC SPS inter-predicted short-term RPS references a missing \
                         SPS short-term set"
                            .into(),
                    )
                })?;
                reconstruct_inter_prediction_flags(&mut sets[index], &reference)?;
            }
            sets
        },
        long_term_ref_pics_present_flag: sps.long_term_ref_pics_present_flag,
        num_long_term_ref_pics_sps: sps.num_long_term_ref_pics_sps,
        lt_ref_pic_poc_lsb_sps: sps
            .lt_ref_pic_poc_lsb_sps
            .iter()
            .take(usize::from(sps.num_long_term_ref_pics_sps))
            .copied()
            .collect(),
        used_by_curr_pic_lt_sps_flag: sps
            .used_by_curr_pic_lt_sps_flag
            .iter()
            .take(usize::from(sps.num_long_term_ref_pics_sps))
            .copied()
            .collect(),
        temporal_mvp_enabled_flag: sps.temporal_mvp_enabled_flag,
        strong_intra_smoothing_enabled_flag: sps.strong_intra_smoothing_enabled_flag,
        vui: sps.vui_parameters_present_flag.then(|| {
            let vui = &sps.vui_parameters;
            HevcVuiParams {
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
                matrix_coeffs: vui.matrix_coeffs,
                chroma_loc_info_present_flag: vui.chroma_loc_info_present_flag,
                chroma_sample_loc_type_top_field: vui.chroma_sample_loc_type_top_field,
                chroma_sample_loc_type_bottom_field: vui.chroma_sample_loc_type_bottom_field,
                neutral_chroma_indication_flag: vui.neutral_chroma_indication_flag,
                field_seq_flag: vui.field_seq_flag,
                frame_field_info_present_flag: vui.frame_field_info_present_flag,
                default_display_window_flag: vui.default_display_window_flag,
                def_disp_win_left_offset: vui.def_disp_win_left_offset,
                def_disp_win_right_offset: vui.def_disp_win_right_offset,
                def_disp_win_top_offset: vui.def_disp_win_top_offset,
                def_disp_win_bottom_offset: vui.def_disp_win_bottom_offset,
                timing_info_present_flag: vui.timing_info_present_flag,
                num_units_in_tick: vui.num_units_in_tick,
                time_scale: vui.time_scale,
                poc_proportional_to_timing_flag: vui.poc_proportional_to_timing_flag,
                num_ticks_poc_diff_one_minus1: vui.num_ticks_poc_diff_one_minus1,
                hrd_parameters_present_flag: vui.hrd_parameters_present_flag,
                bitstream_restriction_flag: vui.bitstream_restriction_flag,
                tiles_fixed_structure_flag: vui.tiles_fixed_structure_flag,
                motion_vectors_over_pic_boundaries_flag: vui
                    .motion_vectors_over_pic_boundaries_flag,
                restricted_ref_pic_lists_flag: vui.restricted_ref_pic_lists_flag,
                min_spatial_segmentation_idc: vui.min_spatial_segmentation_idc,
                max_bytes_per_pic_denom: vui.max_bytes_per_pic_denom,
                max_bits_per_min_cu_denom: vui.max_bits_per_min_cu_denom,
                log2_max_mv_length_horizontal: vui.log2_max_mv_length_horizontal,
                log2_max_mv_length_vertical: vui.log2_max_mv_length_vertical,
            }
        }),
        extension_present_flag: sps.extension_present_flag,
        range_extension: sps_range_extension,
        scc_extension_flag: sps.scc_extension_flag,
        scc_extension: sps_scc_extension,
        dependent_slice_segments_enabled_flag: pps.dependent_slice_segments_enabled_flag,
        output_flag_present_flag: pps.output_flag_present_flag,
        num_extra_slice_header_bits: pps.num_extra_slice_header_bits,
        sign_data_hiding_enabled_flag: pps.sign_data_hiding_enabled_flag,
        cabac_init_present_flag: pps.cabac_init_present_flag,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_l1_default_active_minus1,
        init_qp_minus26: pps.init_qp_minus26,
        constrained_intra_pred_flag: pps.constrained_intra_pred_flag,
        transform_skip_enabled_flag: pps.transform_skip_enabled_flag,
        cu_qp_delta_enabled_flag: pps.cu_qp_delta_enabled_flag,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth,
        cb_qp_offset: pps.cb_qp_offset,
        cr_qp_offset: pps.cr_qp_offset,
        slice_chroma_qp_offsets_present_flag: pps.slice_chroma_qp_offsets_present_flag,
        weighted_pred_flag: pps.weighted_pred_flag,
        weighted_bipred_flag: pps.weighted_bipred_flag,
        transquant_bypass_enabled_flag: pps.transquant_bypass_enabled_flag,
        tiles_enabled_flag: pps.tiles_enabled_flag,
        entropy_coding_sync_enabled_flag: pps.entropy_coding_sync_enabled_flag,
        num_tile_columns_minus1: pps.num_tile_columns_minus1,
        num_tile_rows_minus1: pps.num_tile_rows_minus1,
        uniform_spacing_flag: pps.uniform_spacing_flag,
        column_width_minus1: pps
            .column_width_minus1
            .iter()
            .take(usize::from(pps.num_tile_columns_minus1))
            .copied()
            .collect(),
        row_height_minus1: pps
            .row_height_minus1
            .iter()
            .take(usize::from(pps.num_tile_rows_minus1))
            .copied()
            .collect(),
        loop_filter_across_tiles_enabled_flag: pps.loop_filter_across_tiles_enabled_flag,
        loop_filter_across_slices_enabled_flag: pps.loop_filter_across_slices_enabled_flag,
        deblocking_filter_control_present_flag: pps.deblocking_filter_control_present_flag,
        deblocking_filter_override_enabled_flag: pps.deblocking_filter_override_enabled_flag,
        deblocking_filter_disabled_flag: pps.deblocking_filter_disabled_flag,
        beta_offset_div2: pps.beta_offset_div2,
        tc_offset_div2: pps.tc_offset_div2,
        pps_scaling_list_data_present_flag: pps.scaling_list_data_present_flag,
        pps_scaling_lists: map_scaling_lists(&pps.scaling_list),
        lists_modification_present_flag: pps.lists_modification_present_flag,
        log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
        slice_segment_header_extension_present_flag: pps
            .slice_segment_header_extension_present_flag,
        pps_extension_present_flag: pps.extension_present_flag,
        pps_range_extension,
        pps_scc_extension_flag: pps.scc_extension_flag,
        pps_scc_extension,
    })
}

fn map_vps(vps: &CrosVps) -> HevcVpsParams {
    HevcVpsParams {
        video_parameter_set_id: vps.video_parameter_set_id,
        max_layers_minus1: vps.max_layers_minus1,
        max_sub_layers_minus1: vps.max_sub_layers_minus1,
        temporal_id_nesting_flag: vps.temporal_id_nesting_flag,
        profile_tier_level: map_profile_tier_level(&vps.profile_tier_level),
        sub_layer_ordering_info_present_flag: vps.sub_layer_ordering_info_present_flag,
        max_dec_pic_buffering_minus1: vps.max_dec_pic_buffering_minus1,
        max_num_reorder_pics: vps.max_num_reorder_pics,
        max_latency_increase_plus1: vps.max_latency_increase_plus1,
        max_layer_id: vps.max_layer_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_bench::HEVC_CLIP;

    // The bundled HEVC clip (1920x1080, 24 pictures): AU0 carries VPS/SPS/PPS/SEI
    // plus an IDR_N_LP slice, every later AU is one TRAIL_R slice. The first SPS's
    // profile/level/size/tier are printed by the test below (run --nocapture);
    // they are asserted, not assumed blindly, when they change.
    #[test]
    fn every_hevc_clip_access_unit_parses_with_strictly_increasing_poc() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        assert_eq!(clip.codec, crate::mp4::Codec::Hevc);
        assert_eq!(clip.samples.len(), 24);
        let mut parser = HevcParser::new();
        let mut pocs = Vec::new();
        let mut first_params: Option<HevcParams> = None;
        for (index, au) in clip.samples.iter().enumerate() {
            let info = parser
                .parse_access_unit(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            if index == 0 {
                let ptl = &info.params.profile_tier_level;
                eprintln!(
                    "HEVC clip AU0: profile {} level {} tier {} coded {}x{} display {}x{} \
                     bit_depth_minus8 {}/{} chroma {} log2_max_poc_lsb_minus4 {} \
                     max_dec_pic_buffering_minus1 {:?} nal {} slice_type {:?} temporal_id_plus1 {} rps_deltas {:?}",
                    ptl.general_profile_idc,
                    ptl.general_level_idc,
                    ptl.general_tier_flag,
                    info.params.coded_width,
                    info.params.coded_height,
                    info.params.display_width,
                    info.params.display_height,
                    info.params.bit_depth_luma_minus8,
                    info.params.bit_depth_chroma_minus8,
                    info.params.chroma_format_idc,
                    info.params.log2_max_pic_order_cnt_lsb_minus4,
                    info.params.max_dec_pic_buffering_minus1,
                    info.nal_unit_type,
                    info.slice_type,
                    info.temporal_id_plus1,
                    info.short_term_ref_poc_deltas,
                );
                // The clip's first SPS, pinned: Main profile, level 4.1, tier 0,
                // 8-bit 4:2:0, MaxPicOrderCntLsb = 2^(4+4) = 256.
                assert_eq!(ptl.general_profile_idc, 1, "AU0: Main profile");
                assert_eq!(ptl.general_level_idc, 123, "AU0: level 4.1");
                assert!(!ptl.general_tier_flag, "AU0: tier 0");
                assert_eq!(info.params.bit_depth_luma_minus8, 0, "AU0: 8-bit luma");
                assert_eq!(info.params.bit_depth_chroma_minus8, 0, "AU0: 8-bit chroma");
                assert_eq!(info.params.chroma_format_idc, 1, "AU0: 4:2:0");
                assert_eq!(info.params.log2_max_pic_order_cnt_lsb_minus4, 4, "AU0");
                first_params = Some(info.params.clone());
            } else {
                assert_eq!(
                    info.params,
                    *first_params.as_ref().expect("AU0 params recorded"),
                    "AU {index}: parameter sets stay constant across this clip"
                );
            }
            assert_eq!(info.codec, Codec::Hevc, "AU {index}");
            assert_eq!(
                (info.params.display_width, info.params.display_height),
                (1920, 1080),
                "AU {index}"
            );
            assert!(
                info.params.coded_width >= info.params.display_width
                    && info.params.coded_height >= info.params.display_height,
                "AU {index}: coded size covers the display size"
            );
            assert_eq!(
                info.is_idr,
                index == 0,
                "AU {index}: only the first picture is an IDR"
            );
            assert_eq!(
                info.nal_unit_type,
                if index == 0 { 20 } else { 1 },
                "AU {index}: IDR_N_LP then TRAIL_R (mp4.rs clip layout)"
            );
            assert!(info.is_reference, "AU {index}: IDR/TRAIL_R are references");
            assert_eq!(info.slices.len(), 1, "AU {index}: one slice segment");
            for slice in &info.slices {
                assert!(
                    slice.nal_range.start < slice.nal_range.end,
                    "AU {index} slice range"
                );
                assert!(
                    slice.nal_range.end <= au.len(),
                    "AU {index} slice range inside the AU"
                );
                // The range starts at the NAL header byte: type in bits 1..7.
                assert_eq!(
                    (au[slice.nal_range.start] >> 1) & 0x3F,
                    info.nal_unit_type,
                    "AU {index} slice range starts at its NAL header"
                );
                assert_eq!(slice.segment_address, 0, "AU {index} first CTB");
                assert!(slice.first_slice_segment_in_pic_flag, "AU {index}");
            }
            pocs.push(info.poc);
        }
        eprintln!("HEVC clip POC sequence (decoding order): {pocs:?}");
        assert_eq!(pocs.first(), Some(&0), "POC sequence {pocs:?}");
        // This low-delay clip codes in output order at POC step 1: the derived
        // sequence is exactly 0..24 (strictly increasing, no wrap at 256).
        assert_eq!(
            pocs,
            (0..24).collect::<Vec<i32>>(),
            "POC sequence in decoding order"
        );
    }

    /// Slice-signalled RPS accounting: the parser mirrors cros's measured
    /// `st_rps_bits` and derives the referenced-set delta count, so the D3D12VA
    /// builder can fill `wNumBitsForShortTermRPSInSlice` /
    /// `ucNumDeltaPocsOfRefRpsIdx` instead of refusing. For explicit sets the
    /// measured bit count is cross-checked against an independent Exp-Golomb
    /// recount from the resolved set (the measured count stays authoritative
    /// for inter-predicted sets, whose mirror flags the parser reconstructs
    /// separately, so only its referenced-set derivation is checked here).
    #[test]
    fn slice_signalled_rps_fields_match_the_clip_syntax() {
        fn ue_bits(value: u32) -> u32 {
            2 * (32 - (value + 1).leading_zeros()) - 1
        }
        fn explicit_rps_bits(info: &HevcPictureInfo) -> u32 {
            let set = &info.short_term_ref_pic_set;
            // cros reads `inter_ref_pic_set_prediction_flag` only when
            // `st_rps_idx != 0`, and for a slice `st_rps_idx` is the SPS
            // short_term_ref_pic_set count.
            let mut bits = u32::from(info.params.num_short_term_ref_pic_sets > 0)
                + ue_bits(u32::from(set.num_negative_pics))
                + ue_bits(u32::from(set.num_positive_pics));
            let mut prev = 0i32;
            for &delta in &set.delta_poc_s0 {
                bits += ue_bits((prev - delta - 1) as u32) + 1;
                prev = delta;
            }
            let mut prev = 0i32;
            for &delta in &set.delta_poc_s1 {
                bits += ue_bits((delta - prev - 1) as u32) + 1;
                prev = delta;
            }
            bits
        }

        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        let mut slice_signalled = 0usize;
        for (index, au) in clip.samples.iter().enumerate() {
            let info = parser
                .parse_access_unit(au)
                .unwrap_or_else(|e| panic!("AU {index}: {e}"));
            if info.is_idr || info.short_term_ref_pic_set_sps_flag {
                assert_eq!(info.slice_rps_bit_length, None, "AU {index}");
                assert_eq!(info.slice_rps_ref_delta_count, None, "AU {index}");
                continue;
            }
            slice_signalled += 1;
            let bits = info
                .slice_rps_bit_length
                .unwrap_or_else(|| panic!("AU {index}: slice RPS bit length present"));
            assert!(bits > 0, "AU {index}: slice RPS consumes bits");
            let set = &info.short_term_ref_pic_set;
            if set.inter_ref_pic_set_prediction_flag {
                let ref_idx = usize::from(info.curr_rps_idx)
                    .checked_sub(usize::from(set.delta_idx_minus1) + 1)
                    .expect("AU: referenced RPS index in range");
                let expected = info.params.short_term_ref_pic_sets[ref_idx].num_delta_pocs;
                assert_eq!(
                    info.slice_rps_ref_delta_count,
                    Some(expected),
                    "AU {index}: referenced SPS set's delta count"
                );
            } else {
                assert_eq!(
                    info.slice_rps_ref_delta_count,
                    Some(0),
                    "AU {index}: explicit set carries no referenced count"
                );
                assert_eq!(
                    bits,
                    explicit_rps_bits(&info),
                    "AU {index}: cros measured bits match the Exp-Golomb recount"
                );
            }
            if index == 1 {
                eprintln!(
                    "HEVC clip AU1 slice RPS: bits={bits} ref_delta={:?} inter={} \
                     curr_rps_idx={} delta_idx_minus1={} sps_sets={}",
                    info.slice_rps_ref_delta_count,
                    set.inter_ref_pic_set_prediction_flag,
                    info.curr_rps_idx,
                    set.delta_idx_minus1,
                    info.params.num_short_term_ref_pic_sets,
                );
                assert_eq!(bits, 6, "AU1: ue(1) + ue(0) + ue(0) + 1 used bit");
                assert_eq!(info.slice_rps_ref_delta_count, Some(0));
            }
        }
        assert!(
            slice_signalled > 0,
            "the clip signals its RPS in slice headers (AU1 on)"
        );
    }

    /// cros-codecs discards the inter-predicted `used_by_curr_pic_flag` /
    /// `use_delta_flag` bits while resolving deltas, so the parser
    /// reconstructs them against the referenced set. Synthetic pair
    /// (hand-derived): referenced S0 [-1,-4] / S1 [2] shifted by deltaRps +1
    /// sends -1->0 (dropped by the derivation), -4->-3, 2->3, and the self
    /// entry to +1; signalling used [0,1,0,0] / use_delta [0,1,1,0] over
    /// positions (S0, S0, S1, self) therefore derives S0 [-3] used and
    /// S1 [3] unused — and the zero-crossing entry, whose signalled bits the
    /// resolved deltas cannot distinguish, reconstructs as unused.
    #[test]
    fn inter_predicted_rps_flags_reconstruct_from_resolved_deltas() {
        let reference = HevcShortTermRefPicSet {
            num_negative_pics: 2,
            num_positive_pics: 1,
            used_by_curr_pic_s0: vec![true, true],
            used_by_curr_pic_s1: vec![false],
            delta_poc_s0: vec![-1, -4],
            delta_poc_s1: vec![2],
            num_delta_pocs: 3,
            ..Default::default()
        };
        let mut derived = HevcShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: true,
            delta_rps_sign: false,
            abs_delta_rps_minus1: 0,
            num_negative_pics: 1,
            num_positive_pics: 1,
            used_by_curr_pic_s0: vec![true],
            used_by_curr_pic_s1: vec![false],
            delta_poc_s0: vec![-3],
            delta_poc_s1: vec![3],
            num_delta_pocs: 2,
            ..Default::default()
        };
        reconstruct_inter_prediction_flags(&mut derived, &reference).unwrap();
        assert_eq!(derived.used_by_curr_pic_flag, [false, true, false, false]);
        assert_eq!(derived.use_delta_flag, [false, true, true, false]);

        // A derived entry no referenced entry shifts to cannot be inverted.
        let mut bogus = derived.clone();
        bogus.delta_poc_s1 = vec![4];
        bogus.used_by_curr_pic_flag.clear();
        bogus.use_delta_flag.clear();
        assert!(
            matches!(
                reconstruct_inter_prediction_flags(&mut bogus, &reference),
                Err(ParseError::Malformed(_))
            ),
            "a derived delta outside the shifted referenced set refuses"
        );

        // Explicit sets keep empty mirror flags.
        let mut explicit = reference.clone();
        reconstruct_inter_prediction_flags(&mut explicit, &reference).unwrap();
        assert!(explicit.used_by_curr_pic_flag.is_empty());
        assert!(explicit.use_delta_flag.is_empty());
    }

    /// Bounded deterministic prefix-length sampler for the truncation fuzz
    /// below: every length up to 4096 (parameter sets and NAL headers are
    /// exhausted there), then every 61st length, ±3 around every Annex-B
    /// start-code offset, and the last 64 lengths. Deduplicated and sorted.
    ///
    /// Sampling is sound for the "no truncated prefix panics" invariant: the
    /// parser is deterministic, and a panic class (indexing past a truncated
    /// header, an unbounded count walking off an array) triggers across a
    /// *range* of lengths rather than at one magic byte, while every
    /// structural boundary — short prefixes, each NAL start, the tail — is
    /// still sampled exactly. The previous every-length loop parsed
    /// Σlen ≈ 4.5 GB for this ~95 KB AU (fresh parser per byte, O(n²)) and
    /// timed out the 60 s gate.
    fn sampled_prefix_lengths(au: &[u8]) -> Vec<usize> {
        let len = au.len();
        let head = len.min(4096);
        let mut lengths: Vec<usize> = (0..=head).collect();
        lengths.extend((head + 61..=len).step_by(61));
        for start in 0..len.saturating_sub(2) {
            if au[start] == 0 && au[start + 1] == 0 && au[start + 2] == 1 {
                for at in start.saturating_sub(3)..=(start + 3).min(len) {
                    lengths.push(at);
                }
            }
        }
        lengths.extend(len.saturating_sub(63)..=len);
        lengths.sort_unstable();
        lengths.dedup();
        lengths
    }

    // Sampled prefix lengths of AU0 (see `sampled_prefix_lengths`): Ok or Err
    // are both fine, a panic is not. The parser state is rebuilt per prefix
    // because a truncated stream legitimately desynchronises it. Completion
    // is the assertion: with the workspace's panic=abort the test binary
    // aborts on any cros panic.
    #[test]
    fn no_prefix_of_the_first_hevc_access_unit_panics() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let au = &clip.samples[0];
        let lengths = sampled_prefix_lengths(au);
        assert!(
            lengths.len() > au.len() / 100,
            "sampler must keep a reasonable fraction ({} of {})",
            lengths.len(),
            au.len() + 1
        );
        eprintln!(
            "HEVC AU0 prefix fuzz: {} of {} prefixes sampled",
            lengths.len(),
            au.len() + 1
        );
        for len in lengths {
            let mut parser = HevcParser::new();
            let _ = parser.parse_access_unit(&au[..len]);
        }
    }

    #[test]
    fn a_nal_shorter_than_its_header_is_an_error_not_the_cros_panic() {
        let mut parser = HevcParser::new();
        // One-byte TRAIL_R payload: header byte only, no second header byte.
        let au = [0, 0, 0, 1, 1 << 1];
        assert!(
            matches!(parser.parse_access_unit(&au), Err(ParseError::Malformed(_))),
            "short slice NAL must be a ParseError, not data[hdr_len..]"
        );
        // Same for a one-byte VPS payload after a valid start code.
        let au = [0, 0, 0, 1, 32 << 1];
        assert!(matches!(
            parser.parse_access_unit(&au),
            Err(ParseError::Malformed(_))
        ));
    }

    #[test]
    fn an_out_of_range_sub_layer_count_is_rejected_before_the_parser_indexes_it() {
        let mut parser = HevcParser::new();
        // SPS RBSP first byte 0x0E: vps id 0, max_sub_layers_minus1 = 7, nesting 0.
        // cros would index its 6-entry sub-layer arrays at 6; the guard refuses.
        let au = [0, 0, 0, 1, 33 << 1, 0x01, 0x0E, 0xFF, 0xFF, 0xFF, 0xFF];
        assert!(matches!(
            parser.parse_access_unit(&au),
            Err(ParseError::Malformed(_))
        ));
        // VPS RBSP: id/flags/max_layers in byte 0, max_sub_layers_minus1=7 in byte 1.
        let au = [0, 0, 0, 1, 32 << 1, 0x01, 0x00, 0x0E, 0xFF, 0xFF];
        assert!(matches!(
            parser.parse_access_unit(&au),
            Err(ParseError::Malformed(_))
        ));
    }

    /// Builds a one-NAL PPS access unit signalling `tiles` with the given tile counts
    /// (the PPS syntax prefix the pre-scan walks; trailing fields are absent, so cros
    /// itself would reject the unit — what is asserted is only whether the pre-scan's
    /// tile guard fires first and names the tile arrays).
    fn pps_au(columns_minus1: u32, rows_minus1: u32, tiles_enabled: bool) -> Vec<u8> {
        fn ue(bits: &mut Vec<bool>, value: u32) {
            let code_num = value + 1;
            let leading_zeros = 31 - code_num.leading_zeros();
            for _ in 0..leading_zeros {
                bits.push(false);
            }
            for shift in (0..=leading_zeros).rev() {
                bits.push((code_num >> shift) & 1 == 1);
            }
        }
        fn bit(bits: &mut Vec<bool>, value: bool) {
            bits.push(value);
        }
        let mut bits = Vec::new();
        ue(&mut bits, 0); // pic_parameter_set_id
        ue(&mut bits, 0); // seq_parameter_set_id
        bit(&mut bits, false); // dependent_slice_segments_enabled_flag
        bit(&mut bits, false); // output_flag_present_flag
        for _ in 0..3 {
            bit(&mut bits, false); // num_extra_slice_header_bits
        }
        bit(&mut bits, false); // sign_data_hiding_enabled_flag
        bit(&mut bits, false); // cabac_init_present_flag
        ue(&mut bits, 0); // num_ref_idx_l0_default_active_minus1
        ue(&mut bits, 0); // num_ref_idx_l1_default_active_minus1
        ue(&mut bits, 0); // init_qp_minus26 (se)
        bit(&mut bits, false); // constrained_intra_pred_flag
        bit(&mut bits, false); // transform_skip_enabled_flag
        bit(&mut bits, false); // cu_qp_delta_enabled_flag
        ue(&mut bits, 0); // cb_qp_offset (se)
        ue(&mut bits, 0); // cr_qp_offset (se)
        bit(&mut bits, false); // slice_chroma_qp_offsets_present_flag
        bit(&mut bits, false); // weighted_pred_flag
        bit(&mut bits, false); // weighted_bipred_flag
        bit(&mut bits, false); // transquant_bypass_enabled_flag
        bit(&mut bits, tiles_enabled);
        bit(&mut bits, false); // entropy_coding_sync_enabled_flag
        if tiles_enabled {
            ue(&mut bits, columns_minus1);
            ue(&mut bits, rows_minus1);
        }
        let mut packed = vec![0u8; bits.len().div_ceil(8)];
        for (index, &value) in bits.iter().enumerate() {
            if value {
                packed[index / 8] |= 1 << (7 - (index % 8));
            }
        }
        let mut au = vec![0, 0, 0, 1, 34 << 1, 0x01]; // PPS_NUT
        au.extend(packed);
        // RBSP trailing bits (stop bit + alignment), as every real PPS carries: without
        // them a final all-zero packed byte is Annex-B trailing zeros and the framing
        // scan strips it out from under the tile fields.
        au.push(0x80);
        au
    }

    #[test]
    fn pps_tile_counts_beyond_the_parser_arrays_are_rejected_before_it_indexes_them() {
        let parse = |au: &[u8]| HevcParser::new().parse_access_unit(au);
        // 19 tile columns indexes column_width_minus1[19] in cros's [19] array.
        match parse(&pps_au(19, 0, true)) {
            Err(ParseError::Malformed(message)) => {
                assert!(message.contains("tile"), "named guard: {message}");
            }
            other => panic!("19 tile columns must be refused by the guard, got {other:?}"),
        }
        // 21 tile rows likewise indexes row_height_minus1[21] in cros's [21] array.
        match parse(&pps_au(0, 21, true)) {
            Err(ParseError::Malformed(message)) => {
                assert!(message.contains("tile"), "named guard: {message}");
            }
            other => panic!("21 tile rows must be refused by the guard, got {other:?}"),
        }
        // The boundary counts (18/20) pass the guard; the truncated PPS then fails
        // inside cros for an unrelated reason (no SPS registered), not at a tile array.
        for (columns, rows) in [(18, 20), (18, 0), (0, 20)] {
            match parse(&pps_au(columns, rows, true)) {
                Err(ParseError::Malformed(message)) => {
                    assert!(
                        !message.contains("tile"),
                        "boundary {columns}/{rows} passes the tile guard: {message}"
                    );
                }
                other => panic!("boundary {columns}/{rows} must reach the parser, got {other:?}"),
            }
        }
        // Tiles disabled: no tile fields follow, so nothing is guarded.
        match parse(&pps_au(19, 21, false)) {
            Err(ParseError::Malformed(message)) => {
                assert!(
                    !message.contains("tile"),
                    "tiles-disabled PPS is not tile-guarded: {message}"
                );
            }
            other => panic!("tiles-disabled PPS must reach the parser, got {other:?}"),
        }
    }

    #[test]
    fn a_slice_without_parameter_sets_is_missing_parameter_sets() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        // Samples[1] is a bare TRAIL_R slice with no VPS/SPS/PPS.
        assert_eq!(
            parser.parse_access_unit(&clip.samples[1]),
            Err(ParseError::MissingParameterSets)
        );
    }

    #[test]
    fn an_idr_reanchors_poc_state() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        let mut last_poc = i32::MIN;
        for au in &clip.samples {
            last_poc = parser.parse_access_unit(au).expect("clip AU parses").poc;
        }
        assert!(last_poc > 0, "clip advanced the POC state to {last_poc}");
        // Re-feeding AU0 (same SPS id, so this exercises the IDR re-anchor; the
        // sps-id-change path resets via HevcPocState::reset in active_params,
        // unit-tested in poc.rs) returns POC 0 again rather than continuing.
        let info = parser
            .parse_access_unit(&clip.samples[0])
            .expect("AU0 reparse parses");
        assert!(info.is_idr);
        assert_eq!(info.poc, 0);
    }

    #[test]
    fn conformance_crops_are_checked_not_subtracted_unchecked() {
        // Valid cropped window, 4:2:0 units (2, 2): 1920-2*(1+2) x 1088-2*(3+4).
        assert_eq!(display_size(1920, 1088, 1, 1, 2, 3, 4), Ok((1914, 1074)));
        assert_eq!(display_size(1920, 1080, 1, 0, 0, 0, 0), Ok((1920, 1080)));
        // Monochrome/separate units (1, 1).
        assert_eq!(display_size(100, 100, 0, 10, 10, 5, 5), Ok((80, 90)));
        // Oversize offsets on any side refuse with a typed error.
        for (left, right, top, bottom) in [
            (2000, 0, 0, 0),
            (0, 2000, 0, 0),
            (0, 0, 2000, 0),
            (0, 0, 0, 2000),
        ] {
            assert!(
                matches!(
                    display_size(1920, 1080, 1, left, right, top, bottom),
                    Err(ParseError::Malformed(_))
                ),
                "oversize offsets {left}/{right}/{top}/{bottom} must refuse"
            );
        }
        // Absurd (overflow-sized) offsets refuse instead of wrapping.
        assert!(matches!(
            display_size(1920, 1080, 1, 0, u32::MAX, 0, 0),
            Err(ParseError::Malformed(_))
        ));
        // A crop consuming the whole picture refuses (zero display).
        assert!(matches!(
            display_size(100, 100, 1, 25, 25, 0, 0),
            Err(ParseError::Malformed(_))
        ));
        // Unknown chroma array type refuses.
        assert!(matches!(
            display_size(100, 100, 5, 0, 0, 0, 0),
            Err(ParseError::Malformed(_))
        ));
    }

    /// The bench clip's slice segments signal tile/WPP entry points: the parser
    /// mirrors the raw `entry_point_offset_minus1` values per slice segment and
    /// derives the cumulative byte positions relative to the slice data start
    /// (prefix sums of minus1 + 1), so a VA-API subsets buffer and a monotonicity
    /// check both have grounded inputs. Regression for VA-API HEVC refusing these
    /// tiled streams wholesale.
    #[test]
    fn clip_slices_carry_entry_point_offsets() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        for (index, au) in clip.samples.iter().enumerate().take(2) {
            let info = parser.parse_access_unit(au).expect("clip AU parses");
            assert!(
                info.params.tiles_enabled_flag || info.params.entropy_coding_sync_enabled_flag,
                "AU{index} signals tiles or WPP sync"
            );
            assert_eq!(info.slices.len(), 1, "AU{index} is one slice segment");
            let slice = &info.slices[0];
            assert!(
                !slice.entry_point_offsets.is_empty(),
                "AU{index} entry points are present"
            );
            assert_eq!(
                slice.entry_point_offset_minus1.len(),
                slice.entry_point_offsets.len(),
                "AU{index}: raw and cumulative forms agree in length"
            );
            if index == 0 {
                assert_eq!(
                    slice.entry_point_offset_minus1.len() as u32,
                    info.num_entry_point_offsets,
                    "the pic-wide count is the first segment's count"
                );
                assert_eq!(
                    slice.entry_point_offset_minus1, info.entry_point_offset_minus1,
                    "the pic-wide minus-1 values are the first segment's"
                );
            }
            // Cumulative derivation: each step adds that subset's size.
            let mut total = 0u32;
            for (position, (&minus1, &offset)) in slice
                .entry_point_offset_minus1
                .iter()
                .zip(slice.entry_point_offsets.iter())
                .enumerate()
            {
                total += minus1 + 1;
                assert_eq!(
                    offset, total,
                    "AU{index} offset {position} is the prefix sum"
                );
                if position > 0 {
                    assert!(
                        offset > slice.entry_point_offsets[position - 1],
                        "AU{index} offsets strictly increase at {position}"
                    );
                }
            }
            // The last subset still starts inside this segment's NAL payload.
            let nal_len = slice.nal_range.end - slice.nal_range.start;
            assert!(
                (*slice.entry_point_offsets.last().unwrap() as usize) < nal_len,
                "AU{index} last entry point starts inside the NAL ({nal_len} bytes)"
            );
        }
    }

    #[test]
    fn slice_pps_id_mini_walk_reads_the_clip_slices() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        let first = parser.parse_access_unit(&clip.samples[0]).unwrap();
        let first_payload = &clip.samples[0][first.slices[0].nal_range.clone()];
        assert_eq!(
            slice_first_and_pps_id(first_payload, first.is_irap),
            Some((true, u32::from(first.params.pps_id))),
            "AU0 IDR slice: first bit, IRAP bit, ue pps id"
        );
        assert!(
            !slice_uses_long_term_sps(
                &parser.cros,
                slice_first_and_pps_id(first_payload, first.is_irap)
            ),
            "the clip SPS signals no long-term pictures"
        );
        let second = parser.parse_access_unit(&clip.samples[1]).unwrap();
        let second_payload = &clip.samples[1][second.slices[0].nal_range.clone()];
        assert_eq!(
            slice_first_and_pps_id(second_payload, second.is_irap),
            Some((true, u32::from(second.params.pps_id))),
            "AU1 trail slice: first bit, ue pps id (no IRAP bit)"
        );
        assert!(
            !slice_uses_long_term_sps(
                &parser.cros,
                slice_first_and_pps_id(second_payload, second.is_irap)
            ),
            "AU1 also resolves against the clip's non-long-term SPS"
        );
        assert_eq!(
            slice_first_and_pps_id(&[0, 1], false),
            None,
            "truncated RBSP passes through"
        );
    }

    /// The long-term count walk mirrors cros's slice-header prefix: an
    /// SPS-flagged RPS reaches the counts directly, a slice-signalled
    /// explicit RPS and an inter-predicted one are walked bit-exactly, and a
    /// dependent segment signals no long-term syntax at all (total 0).
    #[test]
    fn slice_long_term_walk_counts_entries_before_cros() {
        fn push_ue(bits: &mut Vec<bool>, value: u32) {
            let code = value + 1;
            let zeros = (32 - code.leading_zeros()) as usize - 1;
            bits.extend(vec![false; zeros]);
            for shift in (0..=zeros).rev() {
                bits.push((code >> shift) & 1 == 1);
            }
        }
        fn lt_sps() -> CrosSps {
            CrosSps {
                long_term_ref_pics_present_flag: true,
                num_long_term_ref_pics_sps: 2,
                pic_size_in_ctbs_y: 1,
                ..Default::default()
            }
        }
        // Common head: first segment, pps 0, slice_type ue(1), poc_lsb 4 bits.
        let head = |bits: &mut Vec<bool>| {
            bits.push(true);
            push_ue(bits, 0);
            push_ue(bits, 1);
            bits.extend([false; 4]);
        };

        // SPS-flagged RPS (no SPS sets, so no index bits): ue(2) + ue(15) = 17
        // entries — past cros's [16] arrays — and ue(2) + ue(1) = 3 under it.
        let mut bits = Vec::new();
        head(&mut bits);
        bits.push(true);
        push_ue(&mut bits, 2);
        push_ue(&mut bits, 15);
        let payload = pack_nal([0x02, 0x01], &bits);
        assert_eq!(
            slice_long_term_total(&payload, false, &lt_sps(), false, 0, false),
            Some(17),
            "SPS-flagged slice total counts past the [16] guard"
        );
        let mut bits = Vec::new();
        head(&mut bits);
        bits.push(true);
        push_ue(&mut bits, 2);
        push_ue(&mut bits, 1);
        let payload = pack_nal([0x02, 0x01], &bits);
        assert_eq!(
            slice_long_term_total(&payload, false, &lt_sps(), false, 0, false),
            Some(3)
        );

        // Slice-signalled explicit RPS: num_neg ue(1) + entry ue(0)/used,
        // num_pos ue(0), then ue(1) + ue(1) = 2 long-term entries.
        let mut bits = Vec::new();
        head(&mut bits);
        bits.push(false);
        push_ue(&mut bits, 1);
        push_ue(&mut bits, 0);
        push_ue(&mut bits, 0);
        bits.push(true);
        push_ue(&mut bits, 1);
        push_ue(&mut bits, 1);
        let payload = pack_nal([0x02, 0x01], &bits);
        assert_eq!(
            slice_long_term_total(&payload, false, &lt_sps(), false, 0, false),
            Some(2),
            "explicit slice RPS walk lands on the long-term counts"
        );

        // Slice-signalled inter-predicted RPS against SPS set 0
        // (`num_delta_pocs = 1`): inter bit, ue(delta_idx 0), sign, ue(abs 0),
        // positions used [0, 1] (one use_delta bit), then ue(16) + ue(1) = 17.
        let mut sps = lt_sps();
        sps.num_short_term_ref_pic_sets = 1;
        sps.short_term_ref_pic_set = vec![cros_codecs::codec::h265::parser::ShortTermRefPicSet {
            num_delta_pocs: 1,
            ..Default::default()
        }];
        let mut bits = Vec::new();
        head(&mut bits);
        bits.push(false);
        bits.push(true);
        push_ue(&mut bits, 0);
        bits.push(false);
        push_ue(&mut bits, 0);
        bits.extend([false, true, true]);
        push_ue(&mut bits, 16);
        push_ue(&mut bits, 1);
        let payload = pack_nal([0x02, 0x01], &bits);
        assert_eq!(
            slice_long_term_total(&payload, false, &sps, false, 0, false),
            Some(17),
            "predicted slice RPS walk lands on the long-term counts"
        );

        // Dependent non-first segment: no long-term syntax (total 0), even
        // with garbage after the dependent bit. Bits: first=0, pps ue(0),
        // dependent=1, then padding garbage (pic_size_in_ctbs_y = 1, so the
        // segment address consumes 0 bits either way).
        let mut bits = vec![false];
        push_ue(&mut bits, 0);
        bits.push(true);
        bits.extend([true, false, true]);
        let payload = pack_nal([0x02, 0x01], &bits);
        assert_eq!(
            slice_long_term_total(&payload, false, &lt_sps(), true, 0, false),
            Some(0),
            "dependent segments signal no long-term entries"
        );
    }

    #[test]
    fn the_clip_vps_ptl_is_mirrored_from_cros() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut parser = HevcParser::new();
        let info = parser.parse_access_unit(&clip.samples[0]).unwrap();
        let vps = info.params.vps.expect("clip AU0 carries a VPS");
        // cros parses the VPS PTL itself; the clip signals the same values in
        // VPS and SPS, and both mirrors must carry them.
        assert_eq!(vps.profile_tier_level.general_profile_idc, 1);
        assert_eq!(
            vps.profile_tier_level.general_level_idc,
            info.params.profile_tier_level.general_level_idc
        );
        assert_eq!(
            vps.profile_tier_level.general_tier_flag,
            info.params.profile_tier_level.general_tier_flag
        );
    }

    /// RBSP bits of a NAL payload (header stripped, emulation prevention
    /// removed, trailing stop bit and padding trimmed).
    fn nal_rbsp_bits(nal: &[u8]) -> Vec<bool> {
        let mut bytes = Vec::new();
        let mut zeros = 0u8;
        for &byte in &nal[2..] {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            bytes.push(byte);
            zeros = if byte == 0 {
                zeros.saturating_add(1)
            } else {
                0
            };
        }
        let mut bits: Vec<bool> = bytes
            .iter()
            .flat_map(|byte| (0..8).rev().map(move |shift| (byte >> shift) & 1 == 1))
            .collect();
        while bits.last() == Some(&false) {
            bits.pop();
        }
        bits.pop(); // rbsp_stop_one_bit
        bits
    }

    /// Packs RBSP bits behind a 2-byte NAL header with a fresh trailing stop
    /// bit, byte alignment and emulation prevention.
    fn pack_nal(header: [u8; 2], bits: &[bool]) -> Vec<u8> {
        let mut all: Vec<bool> = bits.to_vec();
        all.push(true);
        while !all.len().is_multiple_of(8) {
            all.push(false);
        }
        let mut out = header.to_vec();
        let mut zeros = 0u8;
        for chunk in all.chunks(8) {
            let mut byte = 0u8;
            for (index, &bit) in chunk.iter().enumerate() {
                if bit {
                    byte |= 1 << (7 - index);
                }
            }
            if zeros >= 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 {
                zeros.saturating_add(1)
            } else {
                0
            };
        }
        out
    }

    /// Rewrites a clip slice NAL as a non-first segment of the same picture:
    /// first-slice bit cleared, then (when the PPS signals dependent
    /// segments) the dependent bit, then `segment_address` in the
    /// picture-size bit width cros reads. The rest of the header survives
    /// verbatim, so cros parses the segment as a real mid-picture segment.
    fn mid_picture_segment(
        source_nal: &[u8],
        dependent_enabled: bool,
        dependent: bool,
        address_bits: usize,
    ) -> Vec<u8> {
        let mut bits = nal_rbsp_bits(source_nal);
        assert!(bits[0], "source segment starts its picture");
        bits[0] = false;
        // Skip the ue(v) pps id (these TRAIL sources are not IRAP: no
        // no-output bit precedes it).
        let mut at = 1;
        while !bits[at] {
            at += 1;
        }
        at += 1; // leading zeros + the terminating 1
        let mut insert: Vec<bool> = Vec::new();
        if dependent_enabled {
            insert.push(dependent);
        }
        for shift in (0..address_bits).rev() {
            insert.push((1u32 >> shift) & 1 == 1); // segment_address = 1
        }
        bits.splice(at..at, insert);
        pack_nal([source_nal[0], source_nal[1]], &bits)
    }

    fn segment_address_bits(params: &HevcParams) -> usize {
        let ctb_log2 = 3
            + u32::from(params.log2_min_luma_coding_block_size_minus3)
            + u32::from(params.log2_diff_max_min_luma_coding_block_size);
        let cols = params.coded_width.div_ceil(1 << ctb_log2);
        let rows = params.coded_height.div_ceil(1 << ctb_log2);
        let pic_size = cols * rows;
        if pic_size <= 1 {
            0
        } else {
            (pic_size - 1).ilog2() as usize + 1
        }
    }

    #[test]
    fn non_first_segments_before_the_first_do_not_supply_the_picture_header() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        // Reference parse: AU1's own picture identity (POC and LSB) after AU0.
        let mut reference = HevcParser::new();
        reference.parse_access_unit(&clip.samples[0]).unwrap();
        let expected = reference.parse_access_unit(&clip.samples[1]).unwrap();

        // AU0 without its IDR slice: the parameter sets alone.
        let au0_units: Vec<_> = framing::nal_units(&clip.samples[0]).collect();
        let idr_unit = au0_units
            .iter()
            .find(|unit| framing::hevc_nal_type(unit.payload) == Some(20))
            .expect("AU0 carries an IDR slice");
        let prefix = &clip.samples[0][..idr_unit.range.start - idr_unit.start_code_len];
        let au1_nal = framing::nal_units(&clip.samples[1])
            .next()
            .expect("AU1 has a slice")
            .payload
            .to_vec();
        let au2_nal = framing::nal_units(&clip.samples[2])
            .next()
            .expect("AU2 has a slice")
            .payload
            .to_vec();

        let dependent_enabled = expected.params.dependent_slice_segments_enabled_flag;
        let address_bits = segment_address_bits(&expected.params);
        let mut au: Vec<u8> = prefix.to_vec();
        if dependent_enabled {
            // A dependent segment signalling a later POC (AU2's header)
            // ahead of the first segment.
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(&mid_picture_segment(&au2_nal, true, true, address_bits));
        }
        // An independent but non-first segment (also AU2's header).
        au.extend_from_slice(&[0, 0, 0, 1]);
        au.extend_from_slice(&mid_picture_segment(
            &au2_nal,
            dependent_enabled,
            false,
            address_bits,
        ));
        // The real first segment (AU1 verbatim).
        au.extend_from_slice(&[0, 0, 0, 1]);
        au.extend_from_slice(&au1_nal);

        let mut parser = HevcParser::new();
        let info = parser
            .parse_access_unit(&au)
            .expect("AU with a real first segment parses");
        let expected_segments = 2 + usize::from(dependent_enabled);
        assert_eq!(info.slices.len(), expected_segments);
        assert_eq!(
            info.pic_order_cnt_lsb, expected.pic_order_cnt_lsb,
            "POC derives from the first segment, not an earlier mid-picture one"
        );
        assert_eq!(info.poc, expected.poc);
        assert!(
            !info.slices[0].first_slice_segment_in_pic_flag,
            "the spliced segments really are non-first in the AU"
        );
    }

    #[test]
    fn an_access_unit_with_no_first_segment_is_refused() {
        let clip = crate::mp4::read(HEVC_CLIP).unwrap();
        let mut reference = HevcParser::new();
        let first = reference.parse_access_unit(&clip.samples[0]).unwrap();
        let au0_units: Vec<_> = framing::nal_units(&clip.samples[0]).collect();
        let idr_unit = au0_units
            .iter()
            .find(|unit| framing::hevc_nal_type(unit.payload) == Some(20))
            .expect("AU0 carries an IDR slice");
        let prefix = &clip.samples[0][..idr_unit.range.start - idr_unit.start_code_len];
        let au1_nal = framing::nal_units(&clip.samples[1])
            .next()
            .expect("AU1 has a slice")
            .payload
            .to_vec();

        let mut au: Vec<u8> = prefix.to_vec();
        au.extend_from_slice(&[0, 0, 0, 1]);
        au.extend_from_slice(&mid_picture_segment(
            &au1_nal,
            first.params.dependent_slice_segments_enabled_flag,
            false,
            segment_address_bits(&first.params),
        ));

        let mut parser = HevcParser::new();
        match parser.parse_access_unit(&au) {
            Err(ParseError::Malformed(message)) => {
                assert!(
                    message.contains("none starts the picture"),
                    "refusal names the missing first segment: {message}"
                );
            }
            other => panic!("AU without a first segment must refuse, got {other:?}"),
        }
    }

    #[test]
    fn rbsp_bits_streams_past_epb_and_stops_at_header_prefix() {
        // 2-byte NAL header + RBSP bytes containing `00 00 03 00` emulation prevention,
        // `ue(0)` = 1, `ue(2)` = 011, then trailing garbage bytes that should never be needed.
        // Byte 2: 0x00, Byte 3: 0x00, Byte 4: 0x03 (EPB), Byte 5: 0x00, Byte 6: 0b1_011_0000 (0xB0)
        let payload = [0x02, 0x01, 0x00, 0x00, 0x03, 0x00, 0xB0, 0xFF, 0xFF];
        let mut r = RbspBits::new(&payload);
        assert_eq!(r.bits(8), Some(0x00));
        assert_eq!(r.bits(8), Some(0x00));
        // EPB 0x03 after 0x00 0x00 must be skipped cleanly, yielding 0x00 then 0xB0.
        assert_eq!(r.bits(8), Some(0x00));
        assert_eq!(r.ue(), Some(0));
        assert_eq!(r.ue(), Some(2));
        assert_eq!(r.bits(4), Some(0));
        // Trailing bytes only consumed on demand.
        assert_eq!(r.bits(16), Some(0xFFFF));
        assert_eq!(r.bit(), None);
    }

    #[test]
    fn hevc_rps_delta_idx_overflow_returns_none() {
        let sps = CrosSps {
            num_short_term_ref_pic_sets: 1,
            ..Default::default()
        };
        // 2-byte NAL header + inter=1 bit, then overlong ue(v) (>=32 zero bits + 32 suffix bits ->
        // saturates to u32::MAX), then delta_rps_sign=1, abs_delta_rps_minus1=ue(0)=1.
        let payload = [0x02, 0x01, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0];
        let mut r = RbspBits::new(&payload);
        assert_eq!(walk_slice_st_ref_pic_set(&mut r, &sps, 1), None);
    }
}
