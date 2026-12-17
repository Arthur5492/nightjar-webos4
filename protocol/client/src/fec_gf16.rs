//! GF(2^16) Leopard-RS video FEC on the receive side, for a stream that negotiated it
//! (`rubylight_protocol::fec_gf16`): a block's lost data shards rebuilt from its parity
//! ([`Gf16Decoder`]), and a frame put back together from its blocks ([`Gf16FrameAssembler`]).
//!
//! A stream that did not ask keeps Moonlight's GF(2^8) code ([`crate::fec::ReedSolomon`]) and
//! never reaches this module. Each packet carries its block's shape in a
//! [`BlockHeader`], parity covers the payload only, and the frame index, the frame header and the
//! last packet's length are as Moonlight frames them.
//!
//! The decoder is `reed-solomon-simd`, driven as Punktfunk's GF(2^16) coder drives it
//! (`punktfunk-core/src/fec/gf16.rs`: a cached decoder reset per block, restored shards copied
//! into the caller's slots), Copyright (c) 2026 unom - Enrico Bühler, used under MIT
//! (<https://github.com/punktfunk/punktfunk>).

use reed_solomon_simd::ReedSolomonDecoder;
use rubylight_protocol::fec_gf16::{self, BlockHeader};

use crate::fec::FecError;

/// Rebuilds lost data shards, keeping one decoder across blocks and reshaping it for each.
#[derive(Default)]
pub struct Gf16Decoder {
    decoder: Option<ReedSolomonDecoder>,
}

impl Gf16Decoder {
    /// Fills the data shards `have` marks missing, from those present and the parity shards in
    /// `recovery` (`(parity index, bytes)`, each index below `parity_count`). Every shard is
    /// `data[0].len()` bytes, an even number. Present shards are left as they are.
    pub fn reconstruct(
        &mut self,
        parity_count: usize,
        data: &mut [&mut [u8]],
        have: &[bool],
        recovery: &[(usize, &[u8])],
    ) -> Result<(), FecError> {
        let len = data.first().map_or(0, |shard| shard.len());
        if data.is_empty()
            || have.len() != data.len()
            || !fec_gf16::shard_bytes_ok(len)
            || data.iter().any(|shard| shard.len() != len)
            || recovery
                .iter()
                .any(|&(j, bytes)| j >= parity_count || bytes.len() != len)
        {
            return Err(FecError::BadShards);
        }
        let missing = have.iter().filter(|present| !**present).count();
        if missing == 0 {
            return Ok(());
        }
        if missing > recovery.len() {
            return Err(FecError::TooFewShards);
        }
        let failed = |_| FecError::BadShards;
        let decoder = match self.decoder.as_mut() {
            Some(decoder) => {
                decoder
                    .reset(data.len(), parity_count, len)
                    .map_err(failed)?;
                decoder
            }
            None => self
                .decoder
                .insert(ReedSolomonDecoder::new(data.len(), parity_count, len).map_err(failed)?),
        };
        for (index, shard) in data.iter().enumerate().filter(|&(index, _)| have[index]) {
            decoder
                .add_original_shard(index, &**shard)
                .map_err(failed)?;
        }
        for &(index, bytes) in recovery {
            decoder.add_recovery_shard(index, bytes).map_err(failed)?;
        }
        let restored = decoder.decode().map_err(|_| FecError::TooFewShards)?;
        for (index, shard) in data
            .iter_mut()
            .enumerate()
            .filter(|(index, _)| !have[*index])
        {
            shard.copy_from_slice(
                restored
                    .restored_original(index)
                    .ok_or(FecError::TooFewShards)?,
            );
        }
        Ok(())
    }

    /// Flat-buffer variant of [`Self::reconstruct`] used by [`Block::finish`]: operates directly on
    /// contiguous `data` and `parity` slabs with zero per-recovery `Vec` allocations.
    pub(crate) fn reconstruct_flat(
        &mut self,
        shard_bytes: usize,
        data: &mut [u8],
        have: &[bool],
        parity: &[u8],
        parity_have: &[bool],
    ) -> Result<(), FecError> {
        let data_shards = have.len();
        let parity_shards = parity_have.len();
        if data_shards == 0
            || !fec_gf16::shard_bytes_ok(shard_bytes)
            || data.len() != data_shards * shard_bytes
            || parity.len() != parity_shards * shard_bytes
        {
            return Err(FecError::BadShards);
        }
        let missing = have.iter().filter(|present| !**present).count();
        if missing == 0 {
            return Ok(());
        }
        let parity_present = parity_have.iter().filter(|present| **present).count();
        if missing > parity_present {
            return Err(FecError::TooFewShards);
        }
        let failed = |_| FecError::BadShards;
        let decoder = match self.decoder.as_mut() {
            Some(decoder) => {
                decoder
                    .reset(data_shards, parity_shards, shard_bytes)
                    .map_err(failed)?;
                decoder
            }
            None => self.decoder.insert(
                ReedSolomonDecoder::new(data_shards, parity_shards, shard_bytes).map_err(failed)?,
            ),
        };
        for (index, shard) in data.chunks_exact(shard_bytes).enumerate() {
            if have[index] {
                decoder.add_original_shard(index, shard).map_err(failed)?;
            }
        }
        for (index, shard) in parity.chunks_exact(shard_bytes).enumerate() {
            if parity_have[index] {
                decoder.add_recovery_shard(index, shard).map_err(failed)?;
            }
        }
        let restored = decoder.decode().map_err(|_| FecError::TooFewShards)?;
        for (index, shard) in data.chunks_exact_mut(shard_bytes).enumerate() {
            if !have[index] {
                shard.copy_from_slice(
                    restored
                        .restored_original(index)
                        .ok_or(FecError::TooFewShards)?,
                );
            }
        }
        Ok(())
    }
}

/// One block's shards as they arrive: data in place in one buffer, parity in a flat reusable buffer.
struct Block {
    data_shards: usize,
    parity_shards: usize,
    shard_bytes: usize,
    data: Vec<u8>,
    data_len: usize,
    have: Vec<bool>,
    data_received: usize,
    parity_data: Vec<u8>,
    parity_len: usize,
    parity_have: Vec<bool>,
    parity_received: usize,
}

impl Block {
    fn new(header: &BlockHeader, shard_bytes: usize) -> Self {
        let mut block = Self {
            data_shards: 0,
            parity_shards: 0,
            shard_bytes: 0,
            data: Vec::new(),
            data_len: 0,
            have: Vec::new(),
            data_received: 0,
            parity_data: Vec::new(),
            parity_len: 0,
            parity_have: Vec::new(),
            parity_received: 0,
        };
        block.reset(header, shard_bytes);
        block
    }

    /// Heap bytes this block holds, filled or not.
    fn retained_bytes(&self) -> usize {
        self.data.capacity()
            + self.parity_data.capacity()
            + self.have.capacity()
            + self.parity_have.capacity()
    }

    /// Gives back the buffers this block holds past `data_need` and `parity_need` bytes by more
    /// than [`RETAIN_FACTOR`]: a block of a jumbo frame does not keep 8 KiB shards for a stream
    /// that went back to normal ones, while frames of one shard size keep their buffers for the
    /// next.
    fn trim_to(&mut self, data_need: usize, parity_need: usize) {
        if self.data.capacity() > data_need.saturating_mul(RETAIN_FACTOR) {
            self.data.truncate(data_need);
            self.data.shrink_to(data_need);
            self.data_len = self.data.len();
        }
        if self.parity_data.capacity() > parity_need.saturating_mul(RETAIN_FACTOR) {
            self.parity_data.truncate(parity_need);
            self.parity_data.shrink_to(parity_need);
            self.parity_len = self.parity_data.len();
        }
    }

    /// Reshapes the block in place, reusing its existing backing allocations across frames
    /// without shrinking or re-zeroing when frame sizes vary.
    fn reset(&mut self, header: &BlockHeader, shard_bytes: usize) {
        let data_shards = usize::from(header.data_shards);
        let parity_shards = usize::from(header.parity_shards);
        self.data_shards = data_shards;
        self.parity_shards = parity_shards;
        self.shard_bytes = shard_bytes;
        let data_len = data_shards * shard_bytes;
        self.data_len = data_len;
        if self.data.len() < data_len {
            self.data.resize(data_len, 0);
        }
        self.have.clear();
        self.have.resize(data_shards, false);
        self.data_received = 0;
        let parity_len = parity_shards * shard_bytes;
        self.parity_len = parity_len;
        if self.parity_data.len() < parity_len {
            self.parity_data.resize(parity_len, 0);
        }
        self.parity_have.clear();
        self.parity_have.resize(parity_shards, false);
        self.parity_received = 0;
    }

    fn active_data(&self) -> &[u8] {
        &self.data[..self.data_len]
    }

    /// Places a shard; a duplicate is dropped, and one of another shape refused.
    fn add(&mut self, header: &BlockHeader, payload: &[u8]) -> Result<(), FecError> {
        if usize::from(header.data_shards) != self.data_shards
            || usize::from(header.parity_shards) != self.parity_shards
            || payload.len() != self.shard_bytes
        {
            return Err(FecError::BadShards);
        }
        let index = usize::from(header.shard_index);
        if let Some(j) = index.checked_sub(self.data_shards) {
            if !self.parity_have[j] {
                self.parity_data[j * self.shard_bytes..(j + 1) * self.shard_bytes]
                    .copy_from_slice(payload);
                self.parity_have[j] = true;
                self.parity_received += 1;
            }
        } else if !self.have[index] {
            self.data[index * self.shard_bytes..(index + 1) * self.shard_bytes]
                .copy_from_slice(payload);
            self.have[index] = true;
            self.data_received += 1;
        }
        Ok(())
    }

    /// Every data shard is here, or enough parity to rebuild the rest.
    fn ready(&self) -> bool {
        self.data_received + self.parity_received >= self.data_shards
    }

    /// Rebuilds the missing data shards, returning how many.
    fn finish(&mut self, decoder: &mut Gf16Decoder) -> Result<usize, FecError> {
        let missing = self.data_shards - self.data_received;
        if missing == 0 {
            return Ok(0);
        }
        decoder.reconstruct_flat(
            self.shard_bytes,
            &mut self.data[..self.data_len],
            &self.have,
            &self.parity_data[..self.parity_len],
            &self.parity_have,
        )?;
        Ok(missing)
    }
}

/// A frame rebuilt from its GF(2^16) packets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gf16Frame {
    /// The frame index of Moonlight's video header.
    pub frame_index: u32,
    /// The frame header's type byte: 1 a P frame, 2 a key frame, 5 the first after an
    /// invalidation.
    pub frame_type: u8,
    /// Host processing latency in tenths of a millisecond.
    pub host_latency: u16,
    /// Host-monotonic capture-start timestamp in microseconds when capture timing was negotiated
    /// (`x-ml-video.captureTiming:1`), or 0 otherwise.
    pub capture_start_host_us: u64,
    /// The encoded picture, without the frame header or the last packet's padding.
    pub data: Vec<u8>,
    /// Data shards rebuilt from parity.
    pub recovered: usize,
}

/// Byte length of the PyroWave `[0, 0, 0, 0]` records envelope wrapping a `payload_len`-byte
/// GF(2^16) picture into `chunk_cap`-byte packets.
pub(crate) fn pyrowave_envelope_len(payload_len: usize, chunk_cap: usize) -> usize {
    let chunk_cap = chunk_cap.max(16);
    let first_take = payload_len.min(chunk_cap - 8);
    let rem = payload_len - first_take;
    let extra_chunks = rem.div_ceil(chunk_cap);
    4 + 8 + 8 + first_take + extra_chunks * 8 + rem
}

/// Writes the PyroWave `[0, 0, 0, 0]` records envelope directly from `slices` (skipping `skip`
/// leading bytes) into `out` in a single copy pass.
pub(crate) fn write_pyrowave_envelope<'a>(
    slices: impl IntoIterator<Item = &'a [u8]>,
    mut skip: usize,
    payload_len: usize,
    host_latency: u16,
    chunk_cap: usize,
    out: &mut Vec<u8>,
) {
    use rubylight_protocol::pyrowave::{
        PACKET_CONTIGUOUS, PACKET_FRAME_END, PACKET_FRAME_START, PACKET_RECORD_START,
    };

    let chunk_cap = chunk_cap.max(16);
    let total_len = 8 + payload_len;
    let last_rem = total_len % chunk_cap;
    let last_len = if last_rem == 0 { chunk_cap } else { last_rem };
    let latency_bytes = host_latency.to_le_bytes();
    let last_len_bytes = (last_len as u16).to_le_bytes();
    let nv_header = [
        1,
        latency_bytes[0],
        latency_bytes[1],
        2,
        last_len_bytes[0],
        last_len_bytes[1],
        0,
        0,
    ];
    let envelope_len = pyrowave_envelope_len(payload_len, chunk_cap);
    out.clear();
    out.reserve(envelope_len);
    out.extend_from_slice(&0u32.to_le_bytes());

    let first_take = payload_len.min(chunk_cap - 8);
    let mut first_flags = PACKET_FRAME_START | PACKET_RECORD_START;
    if first_take == payload_len {
        first_flags |= PACKET_FRAME_END;
    }
    out.extend_from_slice(&((8 + first_take) as u32).to_le_bytes());
    out.extend_from_slice(&first_flags.to_le_bytes());
    out.extend_from_slice(&nv_header);

    let mut chunk_remaining = first_take;
    let mut payload_left = payload_len;
    for mut bytes in slices {
        if payload_left == 0 {
            break;
        }
        if skip >= bytes.len() {
            skip -= bytes.len();
            continue;
        }
        bytes = &bytes[skip..];
        skip = 0;
        while !bytes.is_empty() && payload_left > 0 {
            if chunk_remaining == 0 {
                let next_len = payload_left.min(chunk_cap);
                let mut flags = PACKET_CONTIGUOUS;
                if next_len == payload_left {
                    flags |= PACKET_FRAME_END;
                }
                out.extend_from_slice(&(next_len as u32).to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                chunk_remaining = next_len;
            }
            let take = bytes.len().min(chunk_remaining).min(payload_left);
            out.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            chunk_remaining -= take;
            payload_left -= take;
        }
    }
}

/// A recycled block keeps its buffers up to this multiple of what the next frame's shards need
/// before they are given back, and only trims when the shard size itself dropped by more than
/// this factor: frames of one shard size reuse their buffers across varying block shapes, a
/// jumbo-to-normal shard-size drop does not.
const RETAIN_FACTOR: usize = 2;

/// Aggregate bytes the assembler keeps in recycled blocks. A real frame's blocks stay well
/// under it (a 4K stream's frame is a few hundred KiB of shards, and its blocks' buffers are
/// exactly the next frame's), so a steady stream never reallocates; a frame that leaves more
/// than this behind drops its spare blocks rather than holding the memory. The per-block trim
/// above is what takes a jumbo frame's 8 KiB-shard blocks back down to a normal stream's.
const MAX_RECYCLED_BYTES: usize = 32 * 1024 * 1024;

/// Puts GF(2^16) frames back together, one at a time: the packets of a newer frame drop the
/// one in progress, and packets of an older or finished frame are ignored.
#[derive(Default)]
pub struct Gf16FrameAssembler {
    frame: Option<u32>,
    blocks: Vec<Option<Block>>,
    recycled: Vec<Block>,
    finished: bool,
    decoder: Gf16Decoder,
    capture_timing: bool,
    pyrowave_chunk_cap: usize,
    last_frame_enveloped: bool,
    /// Frames dropped incomplete because a newer one began.
    pub frames_dropped: u64,
}

/// Whether frame index `a` comes before `b`, across the wrap.
fn is_before(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

impl Gf16FrameAssembler {
    /// Configures whether assembled frames carry the 8-byte capture-start timestamp suffix after
    /// the 8-byte Moonlight frame header (`x-ml-video.captureTiming:1`).
    pub fn set_capture_timing(&mut self, enabled: bool) {
        self.capture_timing = enabled;
    }

    /// Formats assembled frames directly into a PyroWave `[0, 0, 0, 0]` records envelope of at
    /// most `chunk_cap`-byte packets during the single gather copy from FEC blocks.
    pub(crate) fn set_pyrowave_records(&mut self, chunk_cap: usize) {
        self.pyrowave_chunk_cap = chunk_cap;
    }

    /// Whether the most recently returned [`Gf16Frame`] was already formatted as a PyroWave
    /// records envelope.
    pub(crate) fn last_frame_enveloped(&self) -> bool {
        self.last_frame_enveloped
    }

    /// Keeps the finished frame's blocks for the next one. A block from a substantially larger
    /// shard size is trimmed toward the arriving frame's need (a jumbo frame's 8 KiB shards do
    /// not stay for a normal stream's), while blocks of the same or a larger shard size keep
    /// their buffers even when the first-arriving block is a multiblock frame's small final
    /// block. The spares stay under [`MAX_RECYCLED_BYTES`] in all.
    fn recycle_blocks(&mut self, header: &BlockHeader, shard_bytes: usize) {
        let data_need = usize::from(header.data_shards) * shard_bytes;
        let parity_need = usize::from(header.parity_shards) * shard_bytes;
        for block in self.blocks.drain(..).flatten() {
            if self.recycled.len() < fec_gf16::MAX_BLOCKS {
                let mut block = block;
                if block.shard_bytes > shard_bytes.saturating_mul(RETAIN_FACTOR) {
                    block.trim_to(data_need, parity_need);
                }
                self.recycled.push(block);
            }
        }
        let mut retained: usize = self.recycled.iter().map(Block::retained_bytes).sum();
        while retained > MAX_RECYCLED_BYTES {
            let Some(block) = self.recycled.pop() else {
                break;
            };
            retained -= block.retained_bytes();
        }
    }

    /// Heap bytes the assembler keeps for the next frame's blocks.
    pub fn retained_bytes(&self) -> usize {
        self.recycled.iter().map(Block::retained_bytes).sum()
    }

    /// Returns the frame index currently held by the assembler, if any.
    pub(crate) fn current_frame(&self) -> Option<u32> {
        self.frame
    }

    /// Blocks can arrive in any order. Only a frame transition needs the
    /// socket reader's reorder grace before `push_into` retires this frame.
    pub(crate) fn would_retire_frame(&self, index: u32) -> bool {
        !self.finished && self.frame.is_some_and(|current| is_before(current, index))
    }

    /// Returns `(data_shards, parity_shards, data_received, parity_received)` summed over the
    /// blocks currently allocated for [`Self::current_frame`].
    pub(crate) fn shard_counts(&self) -> (u32, u32, u32, u32) {
        self.blocks.iter().flatten().fold(
            (0u32, 0u32, 0u32, 0u32),
            |(data, parity, recv_d, recv_p), block| {
                (
                    data.saturating_add(u32::try_from(block.data_shards).unwrap_or(u32::MAX)),
                    parity.saturating_add(u32::try_from(block.parity_shards).unwrap_or(u32::MAX)),
                    recv_d.saturating_add(u32::try_from(block.data_received).unwrap_or(u32::MAX)),
                    recv_p.saturating_add(u32::try_from(block.parity_received).unwrap_or(u32::MAX)),
                )
            },
        )
    }

    /// Returns whether `frame_index` is already finished or older than the frame currently being
    /// assembled, so callers can pre-drop trailing parity before AEAD decryption when arrival
    /// feedback is not active.
    pub fn rejects_frame(&self, frame_index: u32) -> bool {
        match self.frame {
            Some(current) if frame_index == current => self.finished,
            Some(current) => is_before(frame_index, current),
            None => false,
        }
    }

    /// Takes one decrypted video packet; the frame once its last block can be rebuilt. A packet
    /// that is not GF(2^16) framed, or does not match its frame's shape, is refused with
    /// [`FecError::BadShards`]; a block with too little left to rebuild with
    /// [`FecError::TooFewShards`] once its frame is given up.
    pub fn push(&mut self, packet: &[u8]) -> Result<Option<Gf16Frame>, FecError> {
        let mut buf = Vec::new();
        self.push_into(packet, &mut buf)
    }

    /// Like [`Self::push`], reusing `out`'s allocation for the assembled frame payload when a
    /// frame completes. `out` is left untouched when `Ok(None)` or `Err(_)` is returned.
    pub fn push_into(
        &mut self,
        packet: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<Option<Gf16Frame>, FecError> {
        let (header, payload) = fec_gf16::parse_packet(packet).ok_or(FecError::BadShards)?;
        let index = u32::from_le_bytes(packet[20..24].try_into().map_err(|_| FecError::BadShards)?);
        let header_len = if self.capture_timing {
            8 + rubylight_protocol::capture_latency::CAPTURE_TIMING_BYTES
        } else {
            8
        };
        if header.block_count == 1 && header.data_shards == 1 && payload.len() < header_len {
            return Err(FecError::BadShards);
        }
        match self.frame {
            Some(current) if index == current => {
                if self.finished {
                    return Ok(None);
                }
                if self.blocks.len() != usize::from(header.block_count)
                    || self
                        .blocks
                        .iter()
                        .flatten()
                        .any(|block| block.shard_bytes != payload.len())
                {
                    return Err(FecError::BadShards);
                }
            }
            Some(current) if is_before(index, current) => return Ok(None),
            _ => {
                if self.frame.is_some() && !self.finished {
                    self.frames_dropped += 1;
                }
                self.frame = Some(index);
                self.finished = false;
                self.recycle_blocks(&header, payload.len());
                self.blocks
                    .resize_with(usize::from(header.block_count), || None);
            }
        }
        let recycled = &mut self.recycled;
        let slot = &mut self.blocks[usize::from(header.block_index)];
        slot.get_or_insert_with(|| match recycled.pop() {
            Some(mut block) => {
                block.reset(&header, payload.len());
                block
            }
            None => Block::new(&header, payload.len()),
        })
        .add(&header, payload)?;
        if !self
            .blocks
            .iter()
            .all(|block| block.as_ref().is_some_and(Block::ready))
        {
            return Ok(None);
        }
        let mut recovered = 0;
        let mut total_raw = 0usize;
        for block in self.blocks.iter_mut().flatten() {
            recovered += block.finish(&mut self.decoder)?;
            total_raw += block.data_len;
        }
        let slice = payload.len();
        if total_raw < header_len {
            return Err(FecError::BadShards);
        }
        let mut header_buf = [0u8; 16];
        let mut copied = 0;
        for block in self.blocks.iter().flatten() {
            let bytes = block.active_data();
            let take = (header_len - copied).min(bytes.len());
            header_buf[copied..copied + take].copy_from_slice(&bytes[..take]);
            copied += take;
            if copied == header_len {
                break;
            }
        }
        let last = usize::from(u16::from_le_bytes([header_buf[4], header_buf[5]]));
        if header_buf[0] != 1 || last == 0 || last > slice {
            return Err(FecError::BadShards);
        }
        let total = total_raw - slice + last;
        if total < header_len {
            return Err(FecError::BadShards);
        }
        let (frame_type, host_latency) = (
            header_buf[3],
            u16::from_le_bytes([header_buf[1], header_buf[2]]),
        );
        let capture_start_host_us = if self.capture_timing {
            u64::from_le_bytes(
                header_buf[8..16]
                    .try_into()
                    .map_err(|_| FecError::BadShards)?,
            )
        } else {
            0
        };
        let payload_len = total - header_len;
        let mut data = std::mem::take(out);
        if self.pyrowave_chunk_cap > 0 {
            write_pyrowave_envelope(
                self.blocks.iter().flatten().map(Block::active_data),
                header_len,
                payload_len,
                host_latency,
                self.pyrowave_chunk_cap,
                &mut data,
            );
            self.last_frame_enveloped = true;
        } else {
            data.clear();
            data.reserve(payload_len);
            let mut skip = header_len;
            let mut remaining = payload_len;
            for block in self.blocks.iter().flatten() {
                if remaining == 0 {
                    break;
                }
                let bytes = block.active_data();
                if skip >= bytes.len() {
                    skip -= bytes.len();
                    continue;
                }
                let avail = &bytes[skip..];
                skip = 0;
                let take = avail.len().min(remaining);
                data.extend_from_slice(&avail[..take]);
                remaining -= take;
            }
            self.last_frame_enveloped = false;
        }
        self.finished = true;
        Ok(Some(Gf16Frame {
            frame_index: index,
            frame_type,
            host_latency,
            capture_start_host_us,
            data,
            recovered,
        }))
    }
}

#[cfg(test)]
pub(crate) mod tests;
