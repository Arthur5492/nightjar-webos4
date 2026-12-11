//! Strict low-latency decoded picture buffer for the native decoders: a fixed slot pool sized
//! from the SPS `max_num_ref_frames`, zero picture reordering (a picture's slot is usable the
//! moment `apply_picture` returns), and explicit invalidation so the pipeline can drop a
//! `frame_num` range on packet loss with Moonlight RFI semantics. Long-term references pin
//! their slot until MMCO marking, `invalidate_range`, replacement marking, or an IDR clears
//! them. Pure data structure — slot indices are what Phase 2 maps onto Vulkan DPB images or
//! DXVA/VA-API surface indices.
//!
//! Frame numbers are the coded `frame_num` values (modulo `MaxFrameNum`): `slot_of` resolves
//! a wrapped value to the most recent occupant, and `invalidate_range` compares linearly
//! without wrap, matching how the Rubylight host signals reference-frame invalidation for its
//! short, low-latency streams. Field pictures are treated by their frame `frame_num` (the
//! streaming configurations and bundled clips are frame pictures).

use std::fmt;

use super::types::{MmcoOp, PictureInfo};

/// Hard ceiling on DPB slots. H.264 itself caps references at 16 (`max_num_ref_frames` is a
/// 4-bit-scale value in practice); the pool never grows past the SPS bound either way.
pub const MAX_DPB_SLOTS: usize = 16;

/// Why a DPB operation failed. The buffer is left untouched by `Exhausted` inserts only in
/// the sense that no slot was allocated; MMCO validation runs before any marking mutates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpbError {
    /// Every slot is pinned long-term (or capacity is 0): nothing may be evicted.
    Exhausted,
    /// A marking operation outside 1..=6 was signalled.
    UnknownMmco(u8),
}

impl fmt::Display for DpbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted => write!(
                f,
                "decoded picture buffer exhausted: all slots are long-term pinned"
            ),
            Self::UnknownMmco(op) => write!(f, "unknown memory management control operation {op}"),
        }
    }
}

impl std::error::Error for DpbError {}

/// What a slot currently holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Free for allocation.
    Empty,
    /// A non-reference picture: occupies a slot only until the presenter is done with it.
    Transient,
    /// Used for short-term reference.
    ShortTerm,
    /// Used for long-term reference at the slot's `long_term_frame_idx`; pinned.
    LongTerm,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    state: SlotState,
    frame_num: u32,
    poc: i32,
    long_term_frame_idx: u32,
}

impl Slot {
    const EMPTY: Self = Self {
        state: SlotState::Empty,
        frame_num: 0,
        poc: 0,
        long_term_frame_idx: 0,
    };
}

/// One entry of a default reference picture list: the `slot` Phase 2 puts in the hardware
/// session's picture parameters, plus the identity hardware/driver code cross-checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefFrame {
    pub slot: usize,
    pub frame_num: u32,
    pub poc: i32,
    /// `Some(idx)` when the picture is a long-term reference.
    pub long_term_frame_idx: Option<u32>,
}

/// Default-constructed reference lists (H.264 §8.2.4.1), truncated to the active counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefLists {
    pub l0: Vec<RefFrame>,
    pub l1: Vec<RefFrame>,
}

/// The fixed-size decoded picture buffer. Create it from the SPS (`max_num_ref_frames` and
/// `MaxFrameNum` from `log2_max_frame_num_minus4`) when the stream's parameters change.
#[derive(Clone, Debug)]
pub struct Dpb {
    slots: Vec<Slot>,
    max_frame_num: u32,
    max_num_ref_frames: usize,
    max_long_term_frame_idx_plus1: u32,
}

impl Dpb {
    /// A pool of `min(max(1, max_num_ref_frames), MAX_DPB_SLOTS)` slots.
    pub fn new(max_num_ref_frames: u32, max_frame_num: u32) -> Self {
        let capacity = (max_num_ref_frames as usize).clamp(1, MAX_DPB_SLOTS);
        Self {
            slots: vec![Slot::EMPTY; capacity],
            max_frame_num: max_frame_num.max(1),
            max_num_ref_frames: capacity,
            max_long_term_frame_idx_plus1: 0,
        }
    }

    /// Total slots in the pool.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Occupied slots (transient pictures included).
    pub fn len(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state != SlotState::Empty)
            .count()
    }

    /// Whether the pool holds nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The slot holding `frame_num` (the most recent occupant when values repeat after a
    /// `MaxFrameNum` wrap), or `None`.
    pub fn slot_of(&self, frame_num: u32) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state != SlotState::Empty && s.frame_num == frame_num)
            .max_by_key(|(_, s)| s.poc)
            .map(|(index, _)| index)
    }

    /// Whether `frame_num` currently sits in a pinned long-term slot.
    pub fn is_long_term_pinned(&self, frame_num: u32) -> bool {
        self.slot_of(frame_num)
            .is_some_and(|i| self.slots[i].state == SlotState::LongTerm)
    }

    /// Frees the slot holding `frame_num` (presenter finished with the picture).
    pub fn free(&mut self, frame_num: u32) -> bool {
        match self.slot_of(frame_num) {
            Some(index) => {
                self.slots[index] = Slot::EMPTY;
                true
            }
            None => false,
        }
    }

    /// Pins the slot holding `frame_num` as long-term reference `long_term_frame_idx`
    /// (the encoder-driven form is MMCO ops 3/6 during `apply_picture`; this is the API a
    /// control path uses to (re)pin after an RFI recovery resend).
    pub fn mark_long_term(&mut self, frame_num: u32, long_term_frame_idx: u32) -> bool {
        match self.slot_of(frame_num) {
            Some(index) if self.slots[index].state != SlotState::Empty => {
                self.slots[index].state = SlotState::LongTerm;
                self.slots[index].long_term_frame_idx = long_term_frame_idx;
                true
            }
            _ => false,
        }
    }

    /// Moonlight RFI invalidation: frees every occupied slot whose coded `frame_num` lies in
    /// the inclusive range, long-term slots included (a lost range invalidates pinned
    /// references too; the host resends replacements). Returns the freed slot indices in
    /// ascending order for Phase 2 session bookkeeping. An inverted range frees nothing.
    pub fn invalidate_range(&mut self, first_frame_num: u32, last_frame_num: u32) -> Vec<usize> {
        if first_frame_num > last_frame_num {
            return Vec::new();
        }
        let mut freed = Vec::new();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.state != SlotState::Empty
                && (first_frame_num..=last_frame_num).contains(&slot.frame_num)
            {
                *slot = Slot::EMPTY;
                freed.push(index);
            }
        }
        freed
    }

    /// Inserts one decoded picture, applies its reference marking, and returns its slot.
    /// The picture is output-ready immediately (0-reorder): `slot_of(info.frame_num)` resolves
    /// as soon as this returns. IDR pictures clear every prior slot first (Annex C).
    pub fn apply_picture(&mut self, info: &PictureInfo) -> Result<usize, DpbError> {
        for op in &info.ref_marking.ops {
            if !(1..=6).contains(&op.operation) {
                return Err(DpbError::UnknownMmco(op.operation));
            }
        }
        if info.is_idr {
            for slot in &mut self.slots {
                *slot = Slot::EMPTY;
            }
        }
        let index = self.allocate(info)?;
        let slot = &mut self.slots[index];
        slot.frame_num = info.frame_num;
        slot.poc = info.poc;
        slot.state = if !info.is_reference {
            SlotState::Transient
        } else if info.is_idr && info.ref_marking.long_term_reference_flag {
            SlotState::LongTerm
        } else {
            SlotState::ShortTerm
        };
        slot.long_term_frame_idx = 0;
        if info.ref_marking.adaptive {
            let ops: Vec<MmcoOp> = info.ref_marking.ops.clone();
            for op in &ops {
                self.apply_mmco(index, info, op);
            }
        } else if !info.is_idr {
            self.sliding_window(index, info.frame_num);
        }
        Ok(index)
    }

    /// Default reference lists for the next picture, per §8.2.4.1: list 0 is short-term
    /// pictures by descending PicNum then long-term by ascending index; list 1 mirrors it by
    /// ascending POC. Invalidated and transient slots never appear. Counts are the slice
    /// header's active-minus-one values + 1, already applied by the caller.
    pub fn default_ref_lists(
        &self,
        current_frame_num: u32,
        l0_active: u32,
        l1_active: u32,
    ) -> RefLists {
        let mut short_term: Vec<(usize, &Slot)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state == SlotState::ShortTerm)
            .collect();
        let mut long_term: Vec<(usize, &Slot)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state == SlotState::LongTerm)
            .collect();
        long_term.sort_by_key(|(_, s)| s.long_term_frame_idx);

        let to_ref = |entry: &(usize, &Slot)| RefFrame {
            slot: entry.0,
            frame_num: entry.1.frame_num,
            poc: entry.1.poc,
            long_term_frame_idx: (entry.1.state == SlotState::LongTerm)
                .then_some(entry.1.long_term_frame_idx),
        };
        short_term.sort_by_key(|(_, s)| {
            std::cmp::Reverse(self.pic_num_f(s.frame_num, current_frame_num))
        });
        let l0: Vec<RefFrame> = short_term
            .iter()
            .chain(long_term.iter())
            .take(l0_active as usize)
            .map(to_ref)
            .collect();
        short_term.sort_by_key(|(_, s)| s.poc);
        let l1: Vec<RefFrame> = short_term
            .iter()
            .chain(long_term.iter())
            .take(l1_active as usize)
            .map(to_ref)
            .collect();
        RefLists { l0, l1 }
    }

    /// `max_long_term_frame_idx_plus1` as last signalled by MMCO ops 4/5 (0 = none allowed).
    pub fn max_long_term_frame_idx_plus1(&self) -> u32 {
        self.max_long_term_frame_idx_plus1
    }

    /// PicNum of a frame picture relative to the current picture, wrap-adjusted (frame
    /// pictures: `frame_num` itself, slid into ±MaxFrameNum/2 of the current picture).
    fn pic_num_f(&self, frame_num: u32, current_frame_num: u32) -> i32 {
        let frame_num = frame_num as i32;
        let current = current_frame_num as i32;
        let max = self.max_frame_num as i32;
        if frame_num > current && frame_num - current >= max / 2 {
            frame_num - max
        } else if frame_num < current && current - frame_num > max / 2 {
            frame_num + max
        } else {
            frame_num
        }
    }

    /// Finds a free slot, evicting the lowest-POC transient picture first, then the
    /// lowest-POC short-term picture. Long-term slots are never evicted.
    fn allocate(&mut self, info: &PictureInfo) -> Result<usize, DpbError> {
        if let Some(index) = self.slots.iter().position(|s| s.state == SlotState::Empty) {
            return Ok(index);
        }
        let evictable = |state: SlotState| {
            self.slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == state)
                .min_by_key(|(_, s)| s.poc)
                .map(|(index, _)| index)
        };
        // The picture being inserted is not in the pool yet, so nothing evicted is current.
        let _ = info;
        match evictable(SlotState::Transient).or_else(|| evictable(SlotState::ShortTerm)) {
            Some(index) => {
                self.slots[index] = Slot::EMPTY;
                Ok(index)
            }
            None => Err(DpbError::Exhausted),
        }
    }

    /// Annex C sliding-window marking (mode 0): while short-term references exceed the SPS
    /// bound, unmark the one with the smallest PicNum (never the picture just inserted).
    fn sliding_window(&mut self, current_slot: usize, current_frame_num: u32) {
        loop {
            let short_term_count = self
                .slots
                .iter()
                .filter(|s| s.state == SlotState::ShortTerm)
                .count();
            if short_term_count <= self.max_num_ref_frames {
                return;
            }
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(i, s)| *i != current_slot && s.state == SlotState::ShortTerm)
                .min_by_key(|(_, s)| self.pic_num_f(s.frame_num, current_frame_num))
                .map(|(i, _)| i);
            match victim {
                Some(i) => self.slots[i] = Slot::EMPTY,
                None => return,
            }
        }
    }

    /// One mode-1 memory management control operation (§8.2.5.3), frame pictures only.
    fn apply_mmco(&mut self, current_slot: usize, info: &PictureInfo, op: &MmcoOp) {
        let current_pic_num = i32::try_from(info.frame_num).unwrap_or(i32::MAX);
        let by_pic_num = |dpb: &Self, target: i32| {
            dpb.slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == SlotState::ShortTerm)
                .find(|(_, s)| dpb.pic_num_f(s.frame_num, info.frame_num) == target)
                .map(|(i, _)| i)
        };
        match op.operation {
            1 => {
                let target = current_pic_num - op.difference_of_pic_nums_minus1 as i32 - 1;
                if let Some(i) = by_pic_num(self, target) {
                    self.slots[i] = Slot::EMPTY;
                }
            }
            2 => {
                // LongTermPicNum of a frame picture is its LongTermFrameIdx.
                if let Some(i) = self
                    .slots
                    .iter()
                    .enumerate()
                    .find(|(_, s)| {
                        s.state == SlotState::LongTerm
                            && s.long_term_frame_idx == op.long_term_pic_num
                    })
                    .map(|(i, _)| i)
                {
                    self.slots[i] = Slot::EMPTY;
                }
            }
            3 => {
                let target = current_pic_num - op.difference_of_pic_nums_minus1 as i32 - 1;
                if let Some(i) = by_pic_num(self, target) {
                    self.slots[i].state = SlotState::LongTerm;
                    self.slots[i].long_term_frame_idx = op.long_term_frame_idx;
                }
            }
            4 => {
                for slot in &mut self.slots {
                    if slot.state == SlotState::LongTerm {
                        *slot = Slot::EMPTY;
                    }
                }
                self.max_long_term_frame_idx_plus1 = op.max_long_term_frame_idx_plus1;
            }
            5 => {
                for (i, slot) in self.slots.iter_mut().enumerate() {
                    if i != current_slot {
                        *slot = Slot::EMPTY;
                    }
                }
                self.slots[current_slot].state = SlotState::LongTerm;
                self.slots[current_slot].long_term_frame_idx = 0;
                self.max_long_term_frame_idx_plus1 = op.max_long_term_frame_idx_plus1;
            }
            6 => {
                if let Some(i) = self
                    .slots
                    .iter()
                    .enumerate()
                    .find(|(i, s)| {
                        *i != current_slot
                            && s.state == SlotState::LongTerm
                            && s.long_term_frame_idx == op.long_term_frame_idx
                    })
                    .map(|(i, _)| i)
                {
                    self.slots[i] = Slot::EMPTY;
                }
                self.slots[current_slot].state = SlotState::LongTerm;
                self.slots[current_slot].long_term_frame_idx = op.long_term_frame_idx;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_decode::types::{Codec, CodecParams, RefMarking};

    fn info(frame_num: u32, poc: i32) -> PictureInfo {
        info_marked(
            frame_num,
            poc,
            RefMarking {
                adaptive: false,
                no_output_of_prior_pics_flag: false,
                long_term_reference_flag: false,
                ops: Vec::new(),
            },
        )
    }

    fn info_marked(frame_num: u32, poc: i32, ref_marking: RefMarking) -> PictureInfo {
        PictureInfo {
            codec: Codec::H264,
            params: CodecParams {
                codec: Codec::H264,
                profile_idc: 100,
                level_idc: 42,
                chroma_format_idc: 1,
                bit_depth_luma: 8,
                bit_depth_chroma: 8,
                coded_width: 1920,
                coded_height: 1088,
                display_width: 1920,
                display_height: 1080,
                max_num_ref_frames: 1,
                h264: None,
            },
            frame_num,
            poc,
            poc_lsb: poc as u32,
            poc_msb: 0,
            delta_poc_bottom: 0,
            slice_type: crate::native_decode::SliceKind::P,
            is_idr: false,
            idr_pic_id: 0,
            nal_ref_idc: 1,
            is_reference: true,
            ref_marking,
            num_ref_idx_l0_active: 1,
            num_ref_idx_l1_active: 0,
            ref_list_modification_l0: Vec::new(),
            ref_list_modification_l1: Vec::new(),
            slices: Vec::new(),
            sei: Default::default(),
        }
    }

    fn mmco(
        operation: u8,
        difference_of_pic_nums_minus1: u32,
        long_term_pic_num: u32,
        long_term_frame_idx: u32,
    ) -> MmcoOp {
        MmcoOp {
            operation,
            difference_of_pic_nums_minus1,
            long_term_pic_num,
            long_term_frame_idx,
            max_long_term_frame_idx_plus1: 0,
        }
    }

    #[test]
    fn inserts_are_output_ready_immediately_and_freeable() {
        let mut dpb = Dpb::new(4, 16);
        let slot = dpb.apply_picture(&info(7, 14)).unwrap();
        assert_eq!(
            dpb.slot_of(7),
            Some(slot),
            "0-reorder: resolvable as soon as apply returns"
        );
        assert_eq!(dpb.len(), 1);
        assert!(dpb.free(7));
        assert_eq!(dpb.slot_of(7), None);
        assert!(!dpb.free(7), "double free reports false");
    }

    #[test]
    fn pool_is_sized_from_the_sps_and_capped() {
        assert_eq!(Dpb::new(0, 16).capacity(), 1, "at least one slot");
        assert_eq!(Dpb::new(3, 16).capacity(), 3);
        assert_eq!(Dpb::new(99, 16).capacity(), MAX_DPB_SLOTS, "sane bound");
    }

    #[test]
    fn sliding_window_keeps_only_the_sps_bound_of_short_term_refs() {
        // max_num_ref_frames = 2 (capacity 2): after 4 inserts only the newest 2 remain.
        let mut dpb = Dpb::new(2, 16);
        for frame_num in 0..4 {
            dpb.apply_picture(&info(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        assert_eq!(dpb.slot_of(0), None);
        assert_eq!(dpb.slot_of(1), None);
        assert!(dpb.slot_of(2).is_some() && dpb.slot_of(3).is_some());
    }

    #[test]
    fn invalidate_range_frees_short_term_and_long_term_alike() {
        let mut dpb = Dpb::new(8, 16);
        for frame_num in 0..5 {
            dpb.apply_picture(&info(frame_num, frame_num as i32))
                .unwrap();
        }
        assert!(dpb.mark_long_term(2, 0), "pin frame 2 long-term");
        assert!(dpb.is_long_term_pinned(2));
        let freed = dpb.invalidate_range(1, 3);
        assert_eq!(freed.len(), 3, "frames 1, 2 (LTR), 3 freed");
        assert_eq!(dpb.slot_of(2), None, "RFI kills the pinned LTR too");
        assert!(dpb.slot_of(0).is_some() && dpb.slot_of(4).is_some());
        assert!(
            dpb.invalidate_range(9, 4).is_empty(),
            "inverted range frees nothing"
        );
        // Invalidated slots drop out of reference lists.
        let lists = dpb.default_ref_lists(5, 8, 8);
        assert!(
            lists
                .l0
                .iter()
                .all(|r| r.frame_num == 0 || r.frame_num == 4)
        );
    }

    #[test]
    fn long_term_pins_survive_eviction_pressure_until_exhaustion() {
        let mut dpb = Dpb::new(2, 16);
        dpb.apply_picture(&info(0, 0)).unwrap();
        assert!(dpb.mark_long_term(0, 0));
        // Pool pressure evicts short-term pictures, never the pin.
        for frame_num in 1..6 {
            dpb.apply_picture(&info(frame_num, frame_num as i32))
                .unwrap();
            assert!(
                dpb.is_long_term_pinned(0),
                "pin survives insert of frame {frame_num}"
            );
        }
        // Pin the remaining slot too: the next insert has nowhere to go.
        let survivor = dpb.slot_of(5).expect("newest short-term survivor");
        assert!(dpb.mark_long_term(5, 1));
        let _ = survivor;
        assert_eq!(dpb.apply_picture(&info(6, 6)), Err(DpbError::Exhausted));
    }

    #[test]
    fn mmco_promotes_unmarks_and_clears() {
        let mut dpb = Dpb::new(8, 16);
        for frame_num in 0..4 {
            dpb.apply_picture(&info(frame_num, frame_num as i32))
                .unwrap();
        }
        // Op 3 on frame 4: picture with PicNum 4-(1+1)=2 becomes long-term index 0.
        let mut marking = RefMarking {
            adaptive: true,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            ops: vec![mmco(3, 1, 0, 0)],
        };
        dpb.apply_picture(&info_marked(4, 4, marking.clone()))
            .unwrap();
        assert!(dpb.is_long_term_pinned(2), "op3 pinned frame 2");
        // Op 1 on frame 5: unmark PicNum 5-(0+1)=4 (short-term frame 4).
        marking.ops = vec![mmco(1, 0, 0, 0)];
        dpb.apply_picture(&info_marked(5, 5, marking.clone()))
            .unwrap();
        assert_eq!(dpb.slot_of(4), None, "op1 unmarked frame 4");
        assert!(dpb.is_long_term_pinned(2), "frame 2 still pinned");
        // Op 2 on frame 6: unmark long-term index 0 (frame 2).
        marking.ops = vec![mmco(2, 0, 0, 0)];
        dpb.apply_picture(&info_marked(6, 6, marking)).unwrap();
        assert_eq!(dpb.slot_of(2), None, "op2 unmarked the long-term picture");
        assert!(!dpb.is_long_term_pinned(2));
    }

    #[test]
    fn mmco_op5_clears_everything_else_and_pins_current() {
        let mut dpb = Dpb::new(8, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&info(frame_num, frame_num as i32))
                .unwrap();
        }
        let marking = RefMarking {
            adaptive: true,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            ops: vec![MmcoOp {
                operation: 5,
                difference_of_pic_nums_minus1: 0,
                long_term_pic_num: 0,
                long_term_frame_idx: 0,
                max_long_term_frame_idx_plus1: 1,
            }],
        };
        let slot = dpb.apply_picture(&info_marked(3, 3, marking)).unwrap();
        assert_eq!(dpb.slot_of(3), Some(slot));
        assert!(dpb.is_long_term_pinned(3));
        assert_eq!(dpb.slot_of(0), None);
        assert_eq!(dpb.max_long_term_frame_idx_plus1(), 1);
    }

    #[test]
    fn unknown_mmco_is_rejected_before_any_marking() {
        let mut dpb = Dpb::new(8, 16);
        dpb.apply_picture(&info(0, 0)).unwrap();
        let marking = RefMarking {
            adaptive: true,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            ops: vec![mmco(9, 0, 0, 0)],
        };
        assert_eq!(
            dpb.apply_picture(&info_marked(1, 1, marking)),
            Err(DpbError::UnknownMmco(9))
        );
        assert_eq!(dpb.slot_of(1), None, "validation runs before allocation");
        assert!(dpb.slot_of(0).is_some());
    }

    #[test]
    fn idr_clears_prior_pictures_and_honours_the_long_term_flag() {
        let mut dpb = Dpb::new(8, 16);
        for frame_num in 0..3 {
            dpb.apply_picture(&info(frame_num, frame_num as i32))
                .unwrap();
        }
        let mut idr = info(9, 18);
        idr.is_idr = true;
        idr.ref_marking.long_term_reference_flag = true;
        dpb.apply_picture(&idr).unwrap();
        assert_eq!(dpb.slot_of(1), None, "prior pictures cleared by the IDR");
        assert!(
            dpb.is_long_term_pinned(9),
            "IDR long_term_reference_flag pins index 0"
        );
    }

    #[test]
    fn default_lists_order_short_term_by_distance_then_long_term() {
        let mut dpb = Dpb::new(8, 16);
        for frame_num in 0..4 {
            dpb.apply_picture(&info(frame_num, frame_num as i32 * 2))
                .unwrap();
        }
        assert!(dpb.mark_long_term(1, 0));
        // Current picture is frame 4: L0 = short-term descending PicNum (3, 2, 0), then LTR.
        let lists = dpb.default_ref_lists(4, 4, 4);
        let l0: Vec<u32> = lists.l0.iter().map(|r| r.frame_num).collect();
        assert_eq!(l0, [3, 2, 0, 1]);
        assert_eq!(lists.l0[3].long_term_frame_idx, Some(0));
        // Truncation to the slice header's active count.
        assert_eq!(dpb.default_ref_lists(4, 2, 0).l0.len(), 2);
        // Non-reference (transient) pictures never enter the lists.
        let mut transient = info(9, 99);
        transient.is_reference = false;
        transient.nal_ref_idc = 0;
        dpb.apply_picture(&transient).unwrap();
        assert!(
            dpb.default_ref_lists(10, 8, 8)
                .l0
                .iter()
                .all(|r| r.frame_num != 9)
        );
    }
}
