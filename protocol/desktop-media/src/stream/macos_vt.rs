//! Direct VideoToolbox hardware decode path for macOS: Annex-B to AVCC/HVCC/AV1 framing,
//! parameter-set extraction, zero-reorder output queue (`depth <= 1`), pixel-format selection
//! (4:2:0 and 4:4:4, 8-bit and 10-bit), and the `VTDecompressionSession` FFI bridge.
//!
//! `NIGHTJAR_MACOS_VT_DIRECT=0` disables the direct VideoToolbox bridge and falls back to FFmpeg's
//! VideoToolbox decoder without restarting the session.

use std::sync::OnceLock;

/// Environment switch to disable the direct VideoToolbox decode path (`=0`).
pub const VT_DIRECT_ENV: &str = "NIGHTJAR_MACOS_VT_DIRECT";

/// Whether the direct VideoToolbox path is enabled (`NIGHTJAR_MACOS_VT_DIRECT=0` disables it).
pub fn vt_direct_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| vt_direct_wanted(std::env::var(VT_DIRECT_ENV).ok().as_deref()))
}

/// Pure policy check for [`VT_DIRECT_ENV`].
pub fn vt_direct_wanted(setting: Option<&str>) -> bool {
    setting.map(str::trim) != Some("0")
}

/// Codec family handled by the direct VideoToolbox path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtCodec {
    H264,
    Hevc,
    Av1,
}

impl VtCodec {
    /// Short lowercase codec name for logs and overlay labels.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
        }
    }
}

/// Maps a Moonlight `VIDEO_FORMAT_*` bitmask to its direct VideoToolbox codec family,
/// returning `None` for PyroWave.
pub const fn codec_for_format(format: u32) -> Option<VtCodec> {
    if format & nightjar_core::sdp::VIDEO_FORMAT_MASK_PYROWAVE != 0 {
        None
    } else if format & nightjar_core::sdp::VIDEO_FORMAT_MASK_AV1 != 0 {
        Some(VtCodec::Av1)
    } else if format & nightjar_core::sdp::VIDEO_FORMAT_MASK_H265 != 0 {
        Some(VtCodec::Hevc)
    } else {
        Some(VtCodec::H264)
    }
}

/// Whether a stream may open the direct VideoToolbox decode path on macOS: enabled via
/// [`vt_direct_enabled`], hardware decoding requested (`!software_only`), and a format the
/// [`select_pixel_format`] table covers — 4:2:0, 8-bit or 10-bit H.264/HEVC/AV1.
/// Native 4:4:4 stays excluded for now: its CVPixelBuffer fourccs (`444v`/`444f`/
/// `x444`/`xf44`) have no texture route on SDL's Metal renderer, so every 444 direct
/// picture would fail texture creation and force the sticky FFmpeg fallback anyway;
/// FFmpeg handles 444, and the decode-side 4:4:4 code stays for a future Metal
/// biplanar presenter. Packed 4:4:4 (`chroma_packing != 0`) and PyroWave stay excluded:
/// they are not plain CVPixelBuffer surfaces. A format VideoToolbox refuses at session
/// creation fails visibly through the caller's fallback ladder; it is never silently
/// downconverted to 4:2:0.
pub const fn direct_eligible(
    format: u32,
    chroma_packing: u8,
    software_only: bool,
    direct_enabled: bool,
) -> Option<VtCodec> {
    if !direct_enabled
        || software_only
        || chroma_packing != 0
        || format & nightjar_core::sdp::VIDEO_FORMAT_MASK_YUV444 != 0
    {
        return None;
    }
    codec_for_format(format)
}

/// Canonical parameter-set key extracted from an access unit when it carries complete
/// codec headers (SPS+PPS for H.264, VPS+SPS+PPS for HEVC, `av1C` for AV1). Returns
/// `None` for inter frames without headers.
pub fn parameter_set_key(codec: VtCodec, bitstream: &[u8]) -> Option<Vec<u8>> {
    match codec {
        VtCodec::H264 => {
            let sets = extract_h264_parameter_sets(bitstream);
            if !sets.is_complete() {
                return None;
            }
            let mut key = Vec::new();
            for unit in sets.sps.iter().chain(sets.pps.iter()) {
                key.extend_from_slice(&(unit.len() as u32).to_be_bytes());
                key.extend_from_slice(unit);
            }
            Some(key)
        }
        VtCodec::Hevc => {
            let sets = extract_hevc_parameter_sets(bitstream);
            if !sets.is_complete() {
                return None;
            }
            let mut key = Vec::new();
            for unit in sets
                .vps
                .iter()
                .chain(sets.sps.iter())
                .chain(sets.pps.iter())
            {
                key.extend_from_slice(&(unit.len() as u32).to_be_bytes());
                key.extend_from_slice(unit);
            }
            Some(key)
        }
        VtCodec::Av1 => extract_av1c_config(bitstream).map(|cfg| cfg.bytes),
    }
}

/// Per-buffer CoreVideo facts read from a decoded `CVPixelBufferRef` (`0` / `None`
/// indicates the attachment was absent and the caller should fall back to `VideoSetup`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtColorInfo {
    pub color_space: i32,
    pub color_range: i32,
    pub color_trc: i32,
    pub ten_bit: Option<i32>,
    /// The buffer's actual pixel format (`OSType` FourCC,
    /// `CVPixelBufferGetPixelFormatType`), or `0` when absent.
    pub pixel_format: u32,
}

/// The parts of a Dolby Vision RPU the tone map takes, mirroring the Windows-only
/// `media::DolbyVision` the FFmpeg path builds from `AVDOVIMetadata`: the frame's peak in
/// nits (L1's maximum PQ, else the source display's maximum) and whether it is profile 5
/// (IPT pictures without an HDR10 base layer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VtDolbyVision {
    /// The frame's peak in nits: L1's maximum PQ, else the source display's maximum.
    pub peak: Option<f32>,
    /// Profile 5: IPT pictures without an HDR10 base layer (FFmpeg's
    /// `ff_dovi_guess_profile_hevc`: RPU profile 0 with a full-range base layer).
    pub ipt: bool,
}

impl VtDolbyVision {
    /// From the RPU's profile and base-layer range, and its L1 and source maximum in 12-bit
    /// PQ, exactly as `media::DolbyVision::of` maps the FFmpeg-parsed values.
    pub fn of(
        vdr_rpu_profile: u8,
        full_range_base: u8,
        l1_max_pq: Option<u16>,
        source_max_pq: u16,
    ) -> Self {
        let nits = |pq: u16| (pq > 0).then(|| pq_to_nits(f64::from(pq.min(4095)) / 4095.0) as f32);
        Self {
            peak: l1_max_pq.and_then(nits).or_else(|| nits(source_max_pq)),
            ipt: vdr_rpu_profile == 0 && full_range_base != 0,
        }
    }
}

/// Nits of a PQ code value (SMPTE ST 2084), mirroring `stream::direct::pq_nits` so this
/// module stays free of the presenting stack.
fn pq_to_nits(code: f64) -> f64 {
    let p = code.clamp(0.0, 1.0).powf(1.0 / 78.84375);
    10000.0 * ((p - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * p)).powf(1.0 / 0.1593017578125)
}

/// Thread-safe (`Send + Sync + Copy`) picture metadata for a direct VideoToolbox `CVPixelBuffer`,
/// convertible into [`crate::media::FrameInfo`] on the presenting thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VtFrameMeta {
    pub width: i32,
    pub height: i32,
    pub ten_bit: i32,
    pub pts: i64,
    pub color_space: i32,
    pub color_range: i32,
    pub color_trc: i32,
    /// CoreVideo pixel format (`OSType` FourCC, [`VtPixelFormat::fourcc`]) of this picture's
    /// buffer: the buffer's actual `CVPixelBufferGetPixelFormatType`, read by the ObjC bridge
    /// and stamped by the sink (which refuses a buffer whose actual format differs from the
    /// session-requested one — see [`vt_actual_format_matches`]). `0` is the legacy unknown
    /// value (presenters fall back to inferring NV12/P010 from `ten_bit`).
    pub pixel_format: u32,
    /// The picture's HDR10+ (ST 2094-40) scene peak in nits from its SEI message, as
    /// `media::Frame::hdr10_plus_peak` reports for FFmpeg pictures. `None` without HDR10+
    /// (SDR, static HDR10, or H.264/AV1, whose extraction is not implemented here).
    pub hdr10_plus_peak: Option<f32>,
    /// The picture's Dolby Vision RPU summary, as `media::Frame::dolby_vision` reports for
    /// FFmpeg pictures. `None` without an RPU (or a profile this extractor cannot walk).
    pub dolby_vision: Option<VtDolbyVision>,
}

impl VtFrameMeta {
    /// Builds metadata from coded pixel-buffer dimensions and the negotiated [`VideoSetup`].
    pub const fn from_setup(
        width: i32,
        height: i32,
        setup: &nightjar_core::session::VideoSetup,
        pts: i64,
    ) -> Self {
        let ten_bit = if setup.format & nightjar_core::sdp::VIDEO_FORMAT_MASK_10BIT != 0 {
            1
        } else {
            0
        };
        let color_space = match setup.color_space {
            nightjar_core::sdp::COLORSPACE_REC_601 => 5, // AVCOL_SPC_BT470BG
            nightjar_core::sdp::COLORSPACE_REC_2020 => 9, // AVCOL_SPC_BT2020_NCL
            _ => 1,                                      // AVCOL_SPC_BT709
        };
        let color_range = if setup.color_range == nightjar_core::sdp::COLOR_RANGE_FULL {
            2 // AVCOL_RANGE_JPEG
        } else {
            1 // AVCOL_RANGE_MPEG
        };
        // BT.2020 with 10 bits says nothing about the transfer: HDR10 pictures signal PQ in
        // their bitstream (or the session negotiated HDR, which the presenter reads), and
        // 10-bit SDR BT.2020 must not be dressed as PQ. Unspecified (0) keeps both apart;
        // the presenter derives PQ from the negotiated HDR for HDR10 without a VUI transfer.
        let color_trc =
            if setup.color_space == nightjar_core::sdp::COLORSPACE_REC_2020 && ten_bit != 0 {
                0 // unspecified
            } else {
                1 // AVCOL_TRC_BT709
            };
        let full_range = setup.color_range == nightjar_core::sdp::COLOR_RANGE_FULL;
        let yuv444 = setup.format & nightjar_core::sdp::VIDEO_FORMAT_MASK_YUV444 != 0;
        Self {
            width,
            height,
            ten_bit,
            pts,
            color_space,
            color_range,
            color_trc,
            pixel_format: select_pixel_format(ten_bit != 0, yuv444, full_range).fourcc(),
            hdr10_plus_peak: None,
            dolby_vision: None,
        }
    }

    /// Builds metadata preferring per-frame CoreVideo buffer attachments (`color`) and falling back
    /// to [`VideoSetup`] only for fields absent from the decoded pixel buffer.
    pub const fn from_buffer_or_setup(
        width: i32,
        height: i32,
        color: VtColorInfo,
        setup: &nightjar_core::session::VideoSetup,
        pts: i64,
    ) -> Self {
        let fallback = Self::from_setup(width, height, setup, pts);
        let ten_bit = match color.ten_bit {
            Some(v) => v,
            None => fallback.ten_bit,
        };
        let color_space = if color.color_space > 0 {
            color.color_space
        } else {
            fallback.color_space
        };
        let color_range = if color.color_range > 0 {
            color.color_range
        } else {
            fallback.color_range
        };
        let color_trc = if color.color_trc > 0 {
            color.color_trc
        } else {
            fallback.color_trc
        };
        Self {
            width,
            height,
            ten_bit,
            pts,
            color_space,
            color_range,
            color_trc,
            // The buffer's actual format when the bridge reported one; the
            // session-requested fallback otherwise.
            pixel_format: if color.pixel_format != 0 {
                color.pixel_format
            } else {
                fallback.pixel_format
            },
            hdr10_plus_peak: None,
            dolby_vision: None,
        }
    }

    /// Converts into the presenter's [`crate::media::FrameInfo`].
    pub const fn to_frame_info(self) -> crate::media::FrameInfo {
        crate::media::FrameInfo {
            width: self.width,
            height: self.height,
            kind: crate::media::FRAME_VIDEOTOOLBOX,
            ten_bit: self.ten_bit,
            pts: self.pts,
            data: [std::ptr::null_mut(); 3],
            linesize: [0; 3],
            color_space: self.color_space,
            color_range: self.color_range,
            color_trc: self.color_trc,
            centred_chroma: false,
        }
    }
}

/// CoreVideo pixel format (`OSType` FourCC) requested from `VTDecompressionSession`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtPixelFormat {
    /// `kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange` (`'420v'`).
    Nv12Video,
    /// `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange` (`'420f'`).
    Nv12Full,
    /// `kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange` (`'x420'`).
    P010Video,
    /// `kCVPixelFormatType_420YpCbCr10BiPlanarFullRange` (`'xf20'`).
    P010Full,
    /// `kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange` (`'444v'`).
    Yuv444_8Video,
    /// `kCVPixelFormatType_444YpCbCr8BiPlanarFullRange` (`'444f'`).
    Yuv444_8Full,
    /// `kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange` (`'x444'`).
    Yuv444_10Video,
    /// `kCVPixelFormatType_444YpCbCr10BiPlanarFullRange` (`'xf44'`).
    Yuv444_10Full,
}

impl VtPixelFormat {
    /// Four-character CoreVideo `OSType` code passed to `kCVPixelBufferPixelFormatTypeKey`.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::Nv12Video => u32::from_be_bytes(*b"420v"),
            Self::Nv12Full => u32::from_be_bytes(*b"420f"),
            Self::P010Video => u32::from_be_bytes(*b"x420"),
            Self::P010Full => u32::from_be_bytes(*b"xf20"),
            Self::Yuv444_8Video => u32::from_be_bytes(*b"444v"),
            Self::Yuv444_8Full => u32::from_be_bytes(*b"444f"),
            Self::Yuv444_10Video => u32::from_be_bytes(*b"x444"),
            Self::Yuv444_10Full => u32::from_be_bytes(*b"xf44"),
        }
    }

    /// The format with this CoreVideo `OSType` FourCC, or `None` for an unknown value
    /// (including the legacy `0` in [`VtFrameMeta::pixel_format`]).
    pub const fn from_fourcc(fourcc: u32) -> Option<Self> {
        if fourcc == Self::Nv12Video.fourcc() {
            Some(Self::Nv12Video)
        } else if fourcc == Self::Nv12Full.fourcc() {
            Some(Self::Nv12Full)
        } else if fourcc == Self::P010Video.fourcc() {
            Some(Self::P010Video)
        } else if fourcc == Self::P010Full.fourcc() {
            Some(Self::P010Full)
        } else if fourcc == Self::Yuv444_8Video.fourcc() {
            Some(Self::Yuv444_8Video)
        } else if fourcc == Self::Yuv444_8Full.fourcc() {
            Some(Self::Yuv444_8Full)
        } else if fourcc == Self::Yuv444_10Video.fourcc() {
            Some(Self::Yuv444_10Video)
        } else if fourcc == Self::Yuv444_10Full.fourcc() {
            Some(Self::Yuv444_10Full)
        } else {
            None
        }
    }

    /// Whether the surface carries 10-bit components.
    pub const fn is_ten_bit(self) -> bool {
        matches!(
            self,
            Self::P010Video | Self::P010Full | Self::Yuv444_10Video | Self::Yuv444_10Full
        )
    }

    /// Whether the surface carries 4:4:4 chroma subsampling.
    pub const fn is_yuv444(self) -> bool {
        matches!(
            self,
            Self::Yuv444_8Video | Self::Yuv444_8Full | Self::Yuv444_10Video | Self::Yuv444_10Full
        )
    }
}

/// Selects the CoreVideo pixel format matching the negotiated bit depth, chroma subsampling,
/// and color range.
pub const fn select_pixel_format(ten_bit: bool, yuv444: bool, full_range: bool) -> VtPixelFormat {
    match (yuv444, ten_bit, full_range) {
        (false, false, false) => VtPixelFormat::Nv12Video,
        (false, false, true) => VtPixelFormat::Nv12Full,
        (false, true, false) => VtPixelFormat::P010Video,
        (false, true, true) => VtPixelFormat::P010Full,
        (true, false, false) => VtPixelFormat::Yuv444_8Video,
        (true, false, true) => VtPixelFormat::Yuv444_8Full,
        (true, true, false) => VtPixelFormat::Yuv444_10Video,
        (true, true, true) => VtPixelFormat::Yuv444_10Full,
    }
}

/// Whether a decoded buffer's actual pixel format (`CVPixelBufferGetPixelFormatType` FourCC)
/// is exactly the format the session was created with. `0` (absent/unknown) never matches: a
/// buffer whose actual format differs from the requested one must be refused (visible
/// fallback), never presented under the requested format's interpretation.
pub const fn vt_actual_format_matches(requested: VtPixelFormat, actual_fourcc: u32) -> bool {
    actual_fourcc != 0 && actual_fourcc == requested.fourcc()
}

/// One NAL unit slice extracted from an Annex-B bitstream (start code stripped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnexBUnit<'a> {
    pub payload: &'a [u8],
}

/// Zero-allocation Annex-B NAL unit scanner (`0x000001` / `0x00000001` start codes) returning the
/// number of start codes found.
fn for_each_annex_b_unit<'a>(
    bitstream: &'a [u8],
    mut visit: impl FnMut(&'a [u8]) -> Result<(), &'static str>,
) -> Result<usize, &'static str> {
    let mut count = 0usize;
    let mut payload_start: Option<usize> = None;
    let mut i = 0usize;
    while i + 2 < bitstream.len() {
        let sc_len = if bitstream[i] == 0 && bitstream[i + 1] == 0 {
            if bitstream[i + 2] == 1 {
                3
            } else if i + 3 < bitstream.len() && bitstream[i + 2] == 0 && bitstream[i + 3] == 1 {
                4
            } else {
                0
            }
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(start) = payload_start {
                let mut end = i;
                // Trim Annex-B trailing_zero_8bits padding between NAL units.
                while end > start && bitstream[end - 1] == 0 {
                    end -= 1;
                }
                if start < end {
                    visit(&bitstream[start..end])?;
                }
            }
            count += 1;
            payload_start = Some(i + sc_len);
            i += sc_len;
            continue;
        }
        i += 1;
    }
    if let Some(start) = payload_start {
        let mut end = bitstream.len();
        while end > start && bitstream[end - 1] == 0 {
            end -= 1;
        }
        if start < end {
            visit(&bitstream[start..end])?;
        }
    }
    Ok(count)
}

/// Splits an Annex-B H.264/HEVC bitstream (`0x000001` or `0x00000001` start codes) into raw NAL
/// payloads with start codes stripped and empty units ignored.
pub fn split_annex_b(bitstream: &[u8]) -> Vec<AnnexBUnit<'_>> {
    let mut units = Vec::new();
    let _ = for_each_annex_b_unit(bitstream, |payload| {
        units.push(AnnexBUnit { payload });
        Ok(())
    });
    units
}

/// Extracted H.264 parameter sets (`SPS` = NAL type 7, `PPS` = NAL type 8).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct H264ParameterSets {
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl H264ParameterSets {
    /// Whether both SPS and PPS are present so a `CMVideoFormatDescription` can be created.
    pub fn is_complete(&self) -> bool {
        !self.sps.is_empty() && !self.pps.is_empty()
    }
}

/// Extracts H.264 SPS (7) and PPS (8) NAL units from an Annex-B access unit.
pub fn extract_h264_parameter_sets(bitstream: &[u8]) -> H264ParameterSets {
    let mut sets = H264ParameterSets::default();
    for unit in split_annex_b(bitstream) {
        match unit.payload[0] & 0x1F {
            7 => sets.sps.push(unit.payload.to_vec()),
            8 => sets.pps.push(unit.payload.to_vec()),
            _ => {}
        }
    }
    sets
}

/// Extracted HEVC parameter sets (`VPS` = 32, `SPS` = 33, `PPS` = 34).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HevcParameterSets {
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl HevcParameterSets {
    /// Whether VPS, SPS, and PPS are all present for `CMVideoFormatDescriptionCreateFromHEVCParameterSets`.
    pub fn is_complete(&self) -> bool {
        !self.vps.is_empty() && !self.sps.is_empty() && !self.pps.is_empty()
    }
}

/// Extracts HEVC VPS (32), SPS (33), and PPS (34) NAL units from an Annex-B access unit.
pub fn extract_hevc_parameter_sets(bitstream: &[u8]) -> HevcParameterSets {
    let mut sets = HevcParameterSets::default();
    for unit in split_annex_b(bitstream) {
        let nal_type = (unit.payload[0] >> 1) & 0x3F;
        match nal_type {
            32 => sets.vps.push(unit.payload.to_vec()),
            33 => sets.sps.push(unit.payload.to_vec()),
            34 => sets.pps.push(unit.payload.to_vec()),
            _ => {}
        }
    }
    sets
}

/// Converts an Annex-B H.264 or HEVC access unit into 4-byte big-endian length-prefixed AVCC/HVCC
/// sample data inside the caller's reusable `out` scratch buffer, returning `Ok(false)` when the
/// access unit contained only stripped parameter sets / AUDs.
pub fn annex_b_to_length_prefixed_au_into(
    codec: VtCodec,
    bitstream: &[u8],
    strip_param_sets: bool,
    out: &mut Vec<u8>,
) -> Result<bool, &'static str> {
    if codec == VtCodec::Av1 {
        return Err("AV1 uses raw OBU framing rather than 4-byte length-prefixed NAL units");
    }
    out.clear();
    out.reserve(bitstream.len());
    let mut saw_stripped = false;
    let mut saw_unit = false;
    let count = for_each_annex_b_unit(bitstream, |payload| {
        saw_unit = true;
        let is_param = match codec {
            VtCodec::H264 => matches!(payload[0] & 0x1F, 7..=9),
            VtCodec::Hevc => matches!((payload[0] >> 1) & 0x3F, 32..=35),
            VtCodec::Av1 => false,
        };
        if strip_param_sets && is_param {
            saw_stripped = true;
            return Ok(());
        }
        let len = u32::try_from(payload.len()).map_err(|_| "NAL unit exceeds u32::MAX bytes")?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(payload);
        Ok(())
    })?;
    if count == 0 || !saw_unit {
        return Err("no Annex-B NAL start codes in access unit");
    }
    if out.is_empty() {
        return if saw_stripped {
            Ok(false)
        } else {
            Err("access unit contained no decodable NAL units")
        };
    }
    Ok(true)
}

/// Converts an Annex-B H.264 or HEVC access unit into 4-byte big-endian length-prefixed AVCC/HVCC
/// sample data, returning `Ok(None)` when the access unit contained only stripped parameter sets /
/// AUDs so callers can update `CMVideoFormatDescription` without flagging a decode error.
pub fn annex_b_to_length_prefixed_au(
    codec: VtCodec,
    bitstream: &[u8],
    strip_param_sets: bool,
) -> Result<Option<Vec<u8>>, &'static str> {
    let mut out = Vec::new();
    if annex_b_to_length_prefixed_au_into(codec, bitstream, strip_param_sets, &mut out)? {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

/// Converts an Annex-B H.264 or HEVC access unit into 4-byte big-endian length-prefixed AVCC/HVCC
/// sample data, stripping in-band parameter sets and AUD/SEI prefixes when `strip_param_sets` is
/// set so `VTDecompressionSessionDecodeFrame` sees clean VCL slices.
pub fn annex_b_to_length_prefixed(
    codec: VtCodec,
    bitstream: &[u8],
    strip_param_sets: bool,
) -> Result<Vec<u8>, &'static str> {
    annex_b_to_length_prefixed_au(codec, bitstream, strip_param_sets)?
        .ok_or("access unit contained only stripped parameter sets")
}

/// Per-frame dynamic HDR metadata extracted from an access unit before VideoToolbox submission:
/// the HDR10+ scene peak and the Dolby Vision summary, mirroring what the FFmpeg path reads
/// from frame side data (`media::Frame::hdr10_plus_peak` / `dolby_vision`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VtDynamicMetadata {
    pub hdr10_plus_peak: Option<f32>,
    pub dolby_vision: Option<VtDolbyVision>,
}

/// Sentinel stopping [`for_each_annex_b_unit`] once both dynamic-metadata pieces are found.
const DYNAMIC_SCAN_DONE: &str = "vt-dynamic-metadata-scan-done";

/// Extracts HDR10+ and Dolby Vision dynamic metadata from one access unit on the submit-side
/// thread (where the AU already passes for framing), allocation-free: a bounded scan of NAL
/// headers until both pieces are found or the AU ends. HEVC only: HDR10+ from a prefix-SEI
/// `user_data_registered_itu_t_t35` message (terminal provider `0x003C`, application 4) and
/// Dolby Vision from the type-62 RPU NAL. AV1 carries HDR10+/DV in T.35 metadata OBUs and
/// H.264 SEI differs; those stay `None` here rather than guessing at OBU parsing. Malformed or
/// truncated messages yield `None` for that piece instead of an error: a picture without
/// dynamic metadata must decode exactly as before.
pub fn extract_dynamic_metadata(codec: VtCodec, bitstream: &[u8]) -> VtDynamicMetadata {
    let mut found = VtDynamicMetadata::default();
    if codec != VtCodec::Hevc {
        return found;
    }
    let _ = for_each_annex_b_unit(bitstream, |payload| {
        if found.hdr10_plus_peak.is_some() && found.dolby_vision.is_some() {
            return Err(DYNAMIC_SCAN_DONE);
        }
        if payload.len() < 2 {
            return Ok(());
        }
        let nal_type = (payload[0] >> 1) & 0x3F;
        if nal_type == 39 && found.hdr10_plus_peak.is_none() {
            found.hdr10_plus_peak = hdr10_plus_peak_from_sei(payload);
        } else if nal_type == 62 && found.dolby_vision.is_none() {
            found.dolby_vision = dolby_vision_from_rpu(&payload[2..]);
        }
        Ok(())
    });
    found
}

/// MSB-first bit reader over an RBSP byte stream (emulation-prevention bytes skipped on the
/// fly), returning `None` past the end so malformed SEI/RPU payloads stop the walk.
struct RbspReader<'a> {
    data: &'a [u8],
    pos: usize,
    zeros: u8,
    cur: u8,
    left: u32,
    consumed: usize,
}

impl<'a> RbspReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            zeros: 0,
            cur: 0,
            left: 0,
            consumed: 0,
        }
    }

    fn fetch_byte(&mut self) -> Option<u8> {
        loop {
            let byte = *self.data.get(self.pos)?;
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
    }

    /// Next RBSP byte; byte reads only happen at a byte boundary (SEI message framing).
    fn byte(&mut self) -> Option<u8> {
        if self.left != 0 {
            return None;
        }
        let byte = self.fetch_byte()?;
        self.consumed += 8;
        Some(byte)
    }

    fn bits(&mut self, count: u32) -> Option<u32> {
        debug_assert!(count <= 32);
        let mut value = 0u32;
        let mut remaining = count;
        while remaining > 0 {
            if self.left == 0 {
                self.cur = self.fetch_byte()?;
                self.left = 8;
            }
            let take = remaining.min(self.left);
            let shift = self.left - take;
            value = (value << take) | ((u32::from(self.cur) >> shift) & ((1u32 << take) - 1));
            self.left -= take;
            remaining -= take;
            self.consumed += take as usize;
        }
        Some(value)
    }

    fn bit(&mut self) -> Option<u32> {
        self.bits(1)
    }

    fn skip(&mut self, count: usize) -> Option<()> {
        let mut remaining = count;
        while remaining > 0 {
            if self.left == 0 {
                self.cur = self.fetch_byte()?;
                self.left = 8;
            }
            let take = (remaining as u32).min(self.left);
            self.left -= take;
            remaining -= take as usize;
            self.consumed += take as usize;
        }
        Some(())
    }

    fn align(&mut self) {
        self.consumed += self.left as usize;
        self.left = 0;
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0u32;
        loop {
            if self.bit()? == 1 {
                break;
            }
            zeros += 1;
            if zeros >= 32 {
                return None;
            }
        }
        if zeros == 0 {
            return Some(0);
        }
        ((1u32 << zeros) - 1).checked_add(self.bits(zeros)?)
    }

    fn se(&mut self) -> Option<i64> {
        let code = i64::from(self.ue()?);
        Some(if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -code / 2
        })
    }
}

/// First window's largest MaxSCL of an HDR10+ SEI NAL payload (after the 2-byte NAL header),
/// in nits. FFmpeg stores MaxSCL as a rational `raw/100000` of the 10000-nit PQ peak, and
/// `media::Frame::hdr10_plus_peak` maps it back with `10000 * num/den`, i.e. `raw / 10` here.
fn hdr10_plus_peak_from_sei(payload: &[u8]) -> Option<f32> {
    // After the 2-byte HEVC NAL header.
    let mut reader = RbspReader::new(payload.get(2..)?);
    loop {
        let first = reader.byte()?;
        if first == 0x80 {
            return None; // rbsp_trailing_bits: no HDR10+ message in this SEI
        }
        let payload_type = sei_varlen(&mut reader, first)?;
        let size_first = reader.byte()?;
        let payload_size = sei_varlen(&mut reader, size_first)?;
        if payload_type == 4 {
            // user_data_registered_itu_t_t35: HDR10+ is country US, provider 0x003C,
            // provider-oriented code 0x0001, application identifier 4.
            let start = reader.consumed;
            // Bound every T.35 read to this message's declared payload end, so a
            // truncated or short payload can never borrow bits from the next message.
            let end = start.checked_add((payload_size as usize).checked_mul(8)?)?;
            if let Some(peak) = hdr10_plus_peak_from_t35(&mut reader, end) {
                return Some(peak);
            }
            // Not HDR10+ (or malformed): resync at this message's end.
            if reader.consumed > end {
                return None;
            }
            reader.skip(end - reader.consumed)?;
        } else {
            reader.skip((payload_size as usize).checked_mul(8)?)?;
        }
    }
}

/// One SEI payloadType/payloadSize run starting from its first byte (0xFF bytes count 255
/// each, the final byte adds its value).
fn sei_varlen(reader: &mut RbspReader<'_>, first: u8) -> Option<u32> {
    let mut value = 0u32;
    let mut cur = first;
    loop {
        if cur == 0xFF {
            value = value.checked_add(255)?;
            cur = reader.byte()?;
        } else {
            return value.checked_add(u32::from(cur));
        }
    }
}

/// Whether `count` more bits fit before `end` (the payload's declared end in reader bits).
fn t35_fits(reader: &RbspReader<'_>, end: usize, count: usize) -> bool {
    reader
        .consumed
        .checked_add(count)
        .is_some_and(|stop| stop <= end)
}

/// Bounded RBSP byte read for the T.35 walk: `None` without consuming past `end`.
fn t35_byte(reader: &mut RbspReader<'_>, end: usize) -> Option<u8> {
    if !t35_fits(reader, end, 8) {
        return None;
    }
    reader.byte()
}

/// Bounded RBSP bit read for the T.35 walk: `None` without consuming past `end`.
fn t35_bits(reader: &mut RbspReader<'_>, end: usize, count: u32) -> Option<u32> {
    if !t35_fits(reader, end, count as usize) {
        return None;
    }
    reader.bits(count)
}

/// Bounded RBSP skip for the T.35 walk: `None` without consuming past `end`.
fn t35_skip(reader: &mut RbspReader<'_>, end: usize, count: usize) -> Option<()> {
    if !t35_fits(reader, end, count) {
        return None;
    }
    reader.skip(count)
}

/// The HDR10+ peak from one T.35 payload at the reader's byte-aligned start, bounded to
/// `end` (the payload's declared end), or `None` when the payload is not HDR10+ or is
/// truncated within its declared size. Field order mirrors FFmpeg's
/// `av_dynamic_hdr_plus_from_t35`: 6 header bytes, application version, `num_windows`
/// (2 bits), per-extra-window geometry (153 bits each, windows >= 2), targeted-display
/// luminance (27 bits) and its flag, the optional targeted actual-peak matrix
/// (5-bit rows/cols, then rows*cols 4-bit values, rows/cols in 2..=25) when the flag is
/// set, then the first window's three 17-bit MaxSCL values.
fn hdr10_plus_peak_from_t35(reader: &mut RbspReader<'_>, end: usize) -> Option<f32> {
    const HEADER: [u8; 6] = [0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04];
    for want in HEADER {
        if t35_byte(reader, end)? != want {
            return None;
        }
    }
    t35_byte(reader, end)?; // application_version
    let num_windows = t35_bits(reader, end, 2)?;
    if num_windows == 0 {
        return None;
    }
    for _ in 1..num_windows {
        // Extra-window geometry, in FFmpeg's field order (153 bits total).
        t35_skip(reader, end, 16)?; // window_upper_left_corner_x
        t35_skip(reader, end, 16)?; // window_upper_left_corner_y
        t35_skip(reader, end, 16)?; // window_lower_right_corner_x
        t35_skip(reader, end, 16)?; // window_lower_right_corner_y
        t35_skip(reader, end, 16)?; // center_of_ellipse_x
        t35_skip(reader, end, 16)?; // center_of_ellipse_y
        t35_skip(reader, end, 8)?; // rotation_angle
        t35_skip(reader, end, 16)?; // semimajor_axis_internal_ellipse
        t35_skip(reader, end, 16)?; // semimajor_axis_external_ellipse
        t35_skip(reader, end, 16)?; // semiminor_axis_external_ellipse
        t35_skip(reader, end, 1)?; // overlap_process_option
    }
    t35_skip(reader, end, 27)?; // targeted_system_display_maximum_luminance
    if t35_bits(reader, end, 1)? == 1 {
        // targeted_system_display_actual_peak_luminance_flag: matrix follows.
        let rows = t35_bits(reader, end, 5)?;
        let cols = t35_bits(reader, end, 5)?;
        if !(2..=25).contains(&rows) || !(2..=25).contains(&cols) {
            return None;
        }
        t35_skip(reader, end, (rows * cols * 4) as usize)?;
    }
    let mut peak = 0u32;
    for _ in 0..3 {
        peak = peak.max(t35_bits(reader, end, 17)?);
    }
    (peak > 0).then_some(peak as f32 / 10.0)
}

/// Skips one reshaping coefficient exactly as FFmpeg's `get_se_coef` reads it: Exp-Golomb
/// integer plus `coef_log2_denom` fraction bits (fixed point), or one 32-bit float.
fn skip_se_coef(reader: &mut RbspReader<'_>, fixed: bool, denom_bits: u32) -> Option<()> {
    if fixed {
        reader.se()?;
        reader.bits(denom_bits)?;
    } else {
        reader.bits(32)?;
    }
    Some(())
}

/// Same walk for FFmpeg's `get_ue_coef` (NLQ parameters).
fn skip_ue_coef(reader: &mut RbspReader<'_>, fixed: bool, denom_bits: u32) -> Option<()> {
    if fixed {
        reader.ue()?;
        reader.bits(denom_bits)?;
    } else {
        reader.bits(32)?;
    }
    Some(())
}

/// [`VtDolbyVision`] from one HEVC RPU payload (after the 2-byte NAL header), walking only
/// the fields FFmpeg's `ff_dovi_rpu_parse` needs to reach L1 and the source maximum: the
/// `0x19` prefix byte, type-2 header, reshaping mapping (skipped by count), display-management
/// data, and its version-1 extension blocks. Anything this stateless walk cannot do — a
/// `use_prev_vdr_rpu` frame, compressed DM above level 1, an unsupported `rpu_format`, a
/// mapping method past polynomial/MMR — yields `None`, never a guessed peak.
fn dolby_vision_from_rpu(payload: &[u8]) -> Option<VtDolbyVision> {
    let mut reader = RbspReader::new(payload);
    if reader.byte()? != 25 {
        return None; // RPU NAL prefix byte
    }
    if reader.bits(6)? != 2 {
        return None; // rpu_type
    }
    if reader.bits(11)? & 0x700 != 0 {
        return None; // rpu_format: only the format FFmpeg parses here
    }
    let profile = reader.bits(4)? as u8;
    reader.bits(4)?; // vdr_rpu_level
    if reader.bit()? == 0 {
        return None; // vdr_seq_info_present_flag: FFmpeg rejects RPUs without it
    }
    reader.bit()?; // chroma_resampling_explicit_filter_flag (no filter idc follows)
    let (fixed, denom_bits) = match reader.bits(2)? {
        0 => {
            let denom = reader.ue()?;
            if !(13..=32).contains(&denom) {
                return None;
            }
            (true, denom)
        }
        1 => (false, 32),
        _ => return None,
    };
    reader.bits(2)?; // vdr_rpu_normalized_idc
    let bl_full_range = reader.bit()? as u8;
    let bl_bit_depth_minus8 = reader.ue()?;
    if bl_bit_depth_minus8 > 8 {
        return None;
    }
    let el_bit_depth_minus8 = reader.ue()? & 0xFF;
    if el_bit_depth_minus8 > 8 {
        return None;
    }
    if reader.ue()? > 8 {
        return None; // vdr_bit_depth_minus8
    }
    let bl_bit_depth = bl_bit_depth_minus8 + 8;
    let el_bit_depth = el_bit_depth_minus8 + 8;
    reader.bit()?; // spatial_resampling_filter_flag
    let dm_compression = reader.bits(3)?;
    if dm_compression > 1 {
        return None;
    }
    reader.bit()?; // el_spatial_resampling_filter_flag
    let disable_residual = reader.bit()?;
    let dm_present = reader.bit()?;
    if reader.bit()? == 1 {
        // use_prev_vdr_rpu_flag: the mapping lives in an earlier RPU; a stateless
        // per-frame extractor cannot reuse it, so this frame carries no DV summary.
        return None;
    }

    // rpu_data_mapping: walked by count, values discarded.
    reader.ue()?; // vdr_rpu_id
    reader.ue()?; // mapping_color_space
    reader.ue()?; // mapping_chroma_format_idc
    let mut num_pivots = [0u32; 3];
    for slot in &mut num_pivots {
        let minus2 = reader.ue()?;
        if minus2 >= 32 {
            return None; // bounded walk: implausible pivot count
        }
        *slot = minus2 + 2;
        reader.skip((*slot * bl_bit_depth) as usize)?;
    }
    let use_nlq = disable_residual == 0;
    if use_nlq {
        if reader.bits(3)? != 0 {
            return None; // nlq_method_idc: only linear deadzone is walked
        }
        reader.skip((2 * bl_bit_depth) as usize)?;
    }
    if reader.ue()? > 0xFFFE || reader.ue()? > 0xFFFE {
        return None; // num_x/y_partitions_minus1 (FFmpeg validates the +1 sums)
    }
    for pivots in num_pivots {
        for _ in 0..pivots - 1 {
            match reader.ue()? {
                0 => {
                    // Polynomial: order, coefficients.
                    let order_minus1 = reader.ue()?;
                    if order_minus1 > 1 {
                        return None;
                    }
                    if order_minus1 == 0 && reader.bit()? == 1 {
                        return None; // linear interpolation: FFmpeg rejects it here too
                    }
                    for _ in 0..=order_minus1 + 1 {
                        skip_se_coef(&mut reader, fixed, denom_bits)?;
                    }
                }
                1 => {
                    // MMR: order, constant, coefficients.
                    let order_minus1 = reader.bits(2)?;
                    if order_minus1 > 2 {
                        return None;
                    }
                    skip_se_coef(&mut reader, fixed, denom_bits)?;
                    for _ in 0..order_minus1 + 1 {
                        for _ in 0..7 {
                            skip_se_coef(&mut reader, fixed, denom_bits)?;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    if use_nlq {
        for _ in 0..3 {
            reader.skip(el_bit_depth as usize)?;
            skip_ue_coef(&mut reader, fixed, denom_bits)?;
            skip_ue_coef(&mut reader, fixed, denom_bits)?;
            skip_ue_coef(&mut reader, fixed, denom_bits)?;
        }
    }

    let mut source_max_pq = 0u16;
    let mut l1_max_pq: Option<u16> = None;
    if dm_present == 1 {
        let affected = reader.ue()?;
        if affected != reader.ue()? {
            return None; // affected_dm_metadata_id != current_dm_metadata_id
        }
        reader.ue()?; // scene_refresh_flag
        if dm_compression == 0 {
            reader.skip(9 * 16 + 3 * 32 + 9 * 16)?; // ycc_to_rgb, offsets, rgb_to_lms
            reader.skip(16 + 16 + 16 + 32)?; // signal_eotf and its parameters
            if !(8..=16).contains(&reader.bits(5)?) {
                return None; // signal_bit_depth
            }
            reader.skip(2 + 2 + 2)?; // signal_color_space, chroma_format, full_range
            reader.skip(12)?; // source_min_pq
            source_max_pq = reader.bits(12)? as u16;
            reader.skip(10)?; // source_diagonal
        }
        // Version-1 extension blocks: ue(byte length), u8 level, payload. Only L1's
        // maximum PQ (12 bits after its minimum) is taken; other blocks skip by length.
        let num_ext_blocks = reader.ue()?;
        if num_ext_blocks > 64 {
            return None; // bounded walk
        }
        reader.align();
        for _ in 0..num_ext_blocks {
            let block_len = reader.ue()? as usize;
            let level = reader.bits(8)?;
            let start = reader.consumed;
            let block_bits = block_len.checked_mul(8)?;
            if level == 1 {
                if block_bits >= 36 {
                    reader.skip(12)?; // min_pq
                    l1_max_pq = Some(reader.bits(12)? as u16);
                }
                break;
            }
            let end = start.checked_add(block_bits)?;
            if reader.consumed > end {
                return None;
            }
            reader.skip(end - reader.consumed)?;
        }
    }
    Some(VtDolbyVision::of(
        profile,
        bl_full_range,
        l1_max_pq,
        source_max_pq,
    ))
}

/// Strips `OBU_TEMPORAL_DELIMITER` (`obu_type == 2`) OBUs from an AV1 temporal unit into a
/// reusable `out` scratch buffer before wrapping in a CoreMedia `CMSampleBuffer`.
pub fn strip_av1_temporal_delimiters_into(obu_stream: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(obu_stream.len());
    let mut offset = 0usize;
    while offset < obu_stream.len() {
        let header = obu_stream[offset];
        if header & 0x80 != 0 {
            out.clear();
            out.extend_from_slice(obu_stream);
            return;
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        let mut cursor = offset + 1;
        if has_extension {
            if cursor >= obu_stream.len() {
                out.clear();
                out.extend_from_slice(obu_stream);
                return;
            }
            cursor += 1;
        }
        let payload_len = if has_size {
            let Some((len, used)) = read_leb128(&obu_stream[cursor..]) else {
                out.clear();
                out.extend_from_slice(obu_stream);
                return;
            };
            cursor += used;
            len
        } else {
            obu_stream.len() - cursor
        };
        let Some(end) = cursor.checked_add(payload_len) else {
            out.clear();
            out.extend_from_slice(obu_stream);
            return;
        };
        if end > obu_stream.len() {
            out.clear();
            out.extend_from_slice(obu_stream);
            return;
        }
        if obu_type != 2 {
            out.extend_from_slice(&obu_stream[offset..end]);
        }
        offset = end;
    }
}

/// Strips `OBU_TEMPORAL_DELIMITER` (`obu_type == 2`) OBUs from an AV1 temporal unit before
/// wrapping it in a CoreMedia `CMSampleBuffer` (per AV1 ISO BMFF / CoreMedia sample rules).
pub fn strip_av1_temporal_delimiters(obu_stream: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    strip_av1_temporal_delimiters_into(obu_stream, &mut out);
    out
}

/// Minimal ISO BMFF `av1C` codec configuration record built from an AV1 temporal unit's Sequence
/// Header OBU (`obu_type == 1`), used to construct `CMVideoFormatDescription` for `'av01'`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1ConfigRecord {
    pub seq_profile: u8,
    pub seq_level_idx_0: u8,
    pub seq_tier_0: u8,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub chroma_subsampling_x: bool,
    pub chroma_subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub bytes: Vec<u8>,
}

/// Reads an unsigned LEB128 integer from `data` (at most 8 bytes, per AV1 spec §4.10.5).
fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value: u64 = 0;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7F) << (i * 7);
        if byte & 0x80 == 0 {
            return usize::try_from(value).ok().map(|v| (v, i + 1));
        }
    }
    None
}

/// MSB-first bounds-checked bit reader for AV1 Sequence Header OBUs (§5.5.1 / §5.5.2).
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Option<bool> {
        let byte_idx = self.bit_pos / 8;
        let byte = *self.data.get(byte_idx)?;
        let shift = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        Some(((byte >> shift) & 1) != 0)
    }

    fn read_bits(&mut self, count: usize) -> Option<u32> {
        debug_assert!(count <= 32);
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.read_bit()?);
        }
        Some(value)
    }

    fn skip_bits(&mut self, count: usize) -> Option<()> {
        let end = self.bit_pos.checked_add(count)?;
        if end > self.data.len().saturating_mul(8) {
            return None;
        }
        self.bit_pos = end;
        Some(())
    }

    /// Reads an AV1 unsigned variable-length code `uvlc()` (§4.10.3).
    fn read_uvlc(&mut self) -> Option<u32> {
        let mut leading_zeros = 0usize;
        while !self.read_bit()? {
            leading_zeros += 1;
        }
        if leading_zeros >= 32 {
            return Some(u32::MAX);
        }
        let value = self.read_bits(leading_zeros)?;
        Some(value.wrapping_add((1u32 << leading_zeros) - 1))
    }
}

struct ParsedSeqHeader {
    seq_profile: u8,
    seq_level_idx_0: u8,
    seq_tier_0: u8,
    max_frame_width: u32,
    max_frame_height: u32,
    high_bitdepth: bool,
    twelve_bit: bool,
    monochrome: bool,
    chroma_subsampling_x: bool,
    chroma_subsampling_y: bool,
    chroma_sample_position: u8,
}

/// Parses an AV1 Sequence Header OBU payload per AV1 Bitstream Specification §5.5.1–§5.5.5.
fn parse_av1_sequence_header(payload: &[u8]) -> Option<ParsedSeqHeader> {
    let mut br = BitReader::new(payload);
    let seq_profile = br.read_bits(3)? as u8;
    if seq_profile > 2 {
        return None;
    }
    let _still_picture = br.read_bit()?;
    let reduced_still = br.read_bit()?;

    let (seq_level_idx_0, seq_tier_0) = if reduced_still {
        (br.read_bits(5)? as u8, 0u8)
    } else {
        let timing_info_present = br.read_bit()?;
        let mut decoder_model_info_present = false;
        let mut buffer_delay_length_minus_1 = 0usize;
        if timing_info_present {
            br.skip_bits(64)?; // num_units_in_display_tick(32) + time_scale(32)
            if br.read_bit()? {
                // equal_picture_interval -> num_ticks_per_picture_minus_1
                let _ = br.read_uvlc()?;
            }
            decoder_model_info_present = br.read_bit()?;
            if decoder_model_info_present {
                buffer_delay_length_minus_1 = br.read_bits(5)? as usize;
                br.skip_bits(32 + 5 + 5)?;
            }
        }
        let initial_display_delay_present = br.read_bit()?;
        let operating_points_cnt_minus_1 = br.read_bits(5)? as usize;
        let mut level_0 = 0u8;
        let mut tier_0 = 0u8;
        for i in 0..=operating_points_cnt_minus_1 {
            br.skip_bits(12)?; // operating_point_idc
            let level = br.read_bits(5)? as u8;
            let tier = if level > 7 { br.read_bits(1)? as u8 } else { 0 };
            if i == 0 {
                level_0 = level;
                tier_0 = tier;
            }
            if decoder_model_info_present && br.read_bit()? {
                let n = buffer_delay_length_minus_1 + 1;
                br.skip_bits(n * 2 + 1)?;
            }
            if initial_display_delay_present && br.read_bit()? {
                br.skip_bits(4)?; // initial_display_delay_minus_1
            }
        }
        (level_0, tier_0)
    };

    let frame_width_bits_minus_1 = br.read_bits(4)? as usize;
    let frame_height_bits_minus_1 = br.read_bits(4)? as usize;
    let max_frame_width = br
        .read_bits(frame_width_bits_minus_1 + 1)?
        .saturating_add(1);
    let max_frame_height = br
        .read_bits(frame_height_bits_minus_1 + 1)?
        .saturating_add(1);

    let frame_id_numbers_present = if reduced_still { false } else { br.read_bit()? };
    if frame_id_numbers_present {
        br.skip_bits(4 + 3)?; // delta_frame_id_length_minus_2 + additional_frame_id_length_minus_1
    }
    // use_128x128_superblock(1) + enable_filter_intra(1) + enable_intra_edge_filter(1)
    br.skip_bits(3)?;

    if !reduced_still {
        // enable_interintra_compound, enable_masked_compound, enable_warped_motion, enable_dual_filter
        br.skip_bits(4)?;
        let enable_order_hint = br.read_bit()?;
        if enable_order_hint {
            br.skip_bits(2)?; // enable_jnt_comp, enable_ref_frame_mvs
        }
        let seq_force_screen_content_tools = if br.read_bit()? { 2 } else { br.read_bits(1)? };
        if seq_force_screen_content_tools > 0 && !br.read_bit()? {
            // seq_choose_integer_mv == 0 -> seq_force_integer_mv
            br.skip_bits(1)?;
        }
        if enable_order_hint {
            br.skip_bits(3)?; // order_hint_bits_minus_1
        }
    }
    // enable_superres(1) + enable_cdef(1) + enable_restoration(1)
    br.skip_bits(3)?;

    // color_config() (§5.5.2)
    let high_bitdepth = br.read_bit()?;
    let twelve_bit = if seq_profile == 2 && high_bitdepth {
        br.read_bit()?
    } else {
        false
    };
    let monochrome = if seq_profile == 1 {
        false
    } else {
        br.read_bit()?
    };
    let (color_primaries, transfer_characteristics, matrix_coefficients) = if br.read_bit()? {
        (
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
        )
    } else {
        (2, 2, 2)
    };

    let (chroma_subsampling_x, chroma_subsampling_y, chroma_sample_position) = if monochrome {
        br.skip_bits(1)?; // color_range
        (true, true, 0u8)
    } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        (false, false, 0u8)
    } else {
        br.skip_bits(1)?; // color_range
        let (sub_x, sub_y) = match seq_profile {
            0 => (true, true),
            1 => (false, false),
            _ if twelve_bit => {
                let sx = br.read_bit()?;
                let sy = if sx { br.read_bit()? } else { false };
                (sx, sy)
            }
            _ => (true, false),
        };
        let csp = if sub_x && sub_y {
            br.read_bits(2)? as u8
        } else {
            0u8
        };
        (sub_x, sub_y, csp)
    };
    if !monochrome {
        br.skip_bits(1)?; // separate_uv_delta_q
    }
    br.skip_bits(1)?; // film_grain_params_present

    Some(ParsedSeqHeader {
        seq_profile,
        seq_level_idx_0,
        seq_tier_0,
        max_frame_width,
        max_frame_height,
        high_bitdepth,
        twelve_bit,
        monochrome,
        chroma_subsampling_x,
        chroma_subsampling_y,
        chroma_sample_position,
    })
}

/// Extracts the Sequence Header OBU from an AV1 OBU stream and encodes a standard 4-byte + OBU
/// `av1C` box payload for CoreMedia (`kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms`).
pub fn extract_av1c_config(obu_stream: &[u8]) -> Option<Av1ConfigRecord> {
    let mut offset = 0usize;
    while offset < obu_stream.len() {
        let header = obu_stream[offset];
        // Forbidden bit (bit 7) must be zero.
        if header & 0x80 != 0 {
            return None;
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        let mut cursor = offset + 1;
        if has_extension {
            if cursor >= obu_stream.len() {
                return None;
            }
            cursor += 1;
        }
        let payload_len = if has_size {
            let (len, used) = read_leb128(&obu_stream[cursor..])?;
            cursor += used;
            len
        } else {
            obu_stream.len().checked_sub(cursor)?
        };
        let end = cursor.checked_add(payload_len)?;
        if end > obu_stream.len() {
            return None;
        }
        if obu_type == 1 {
            let parsed = parse_av1_sequence_header(&obu_stream[cursor..end])?;
            let mut bytes = Vec::with_capacity(4 + (end - offset));
            // marker=1 (1b) | version=1 (7b)
            bytes.push(0x81);
            // seq_profile(3b) | seq_level_idx_0(5b)
            bytes.push((parsed.seq_profile << 5) | (parsed.seq_level_idx_0 & 0x1F));
            // seq_tier_0(1b) | high_bitdepth(1b) | twelve_bit(1b) | monochrome(1b) |
            // chroma_subsampling_x(1b) | chroma_subsampling_y(1b) | chroma_sample_position(2b)
            bytes.push(
                ((parsed.seq_tier_0 & 1) << 7)
                    | (u8::from(parsed.high_bitdepth) << 6)
                    | (u8::from(parsed.twelve_bit) << 5)
                    | (u8::from(parsed.monochrome) << 4)
                    | (u8::from(parsed.chroma_subsampling_x) << 3)
                    | (u8::from(parsed.chroma_subsampling_y) << 2)
                    | (parsed.chroma_sample_position & 0x03),
            );
            // reserved(3b)=0 | initial_presentation_delay_present(1b)=0 | reserved(4b)=0
            bytes.push(0x00);
            // Exact Sequence Header OBU bytes as `configOBUs`.
            bytes.extend_from_slice(&obu_stream[offset..end]);
            return Some(Av1ConfigRecord {
                seq_profile: parsed.seq_profile,
                seq_level_idx_0: parsed.seq_level_idx_0,
                seq_tier_0: parsed.seq_tier_0,
                max_frame_width: parsed.max_frame_width,
                max_frame_height: parsed.max_frame_height,
                high_bitdepth: parsed.high_bitdepth,
                twelve_bit: parsed.twelve_bit,
                monochrome: parsed.monochrome,
                chroma_subsampling_x: parsed.chroma_subsampling_x,
                chroma_subsampling_y: parsed.chroma_subsampling_y,
                chroma_sample_position: parsed.chroma_sample_position,
                bytes,
            });
        }
        offset = end;
    }
    None
}

/// Zero-reorder single-slot output queue (`depth <= 1`): pushing a newly decoded picture evicts
/// any unconsumed stale picture immediately so decode-to-present latency never builds a multi-frame
/// backlog.
#[derive(Debug)]
pub struct ZeroReorderQueue<T> {
    slot: Option<(u64, T)>,
    dropped: u64,
}

impl<T> Default for ZeroReorderQueue<T> {
    fn default() -> Self {
        Self {
            slot: None,
            dropped: 0,
        }
    }
}

impl<T> ZeroReorderQueue<T> {
    /// Stores `frame` stamped with `pts_us`, dropping any older unread frame in the slot and
    /// returning `true` when a stale frame was evicted. Frames strictly older than the currently
    /// queued `pts_us` are discarded immediately so out-of-order callbacks never step backward.
    pub fn push(&mut self, pts_us: u64, frame: T) -> bool {
        if let Some((queued_pts, _)) = &self.slot {
            if pts_us < *queued_pts {
                self.dropped = self.dropped.saturating_add(1);
                return true;
            }
            self.slot = Some((pts_us, frame));
            self.dropped = self.dropped.saturating_add(1);
            return true;
        }
        self.slot = Some((pts_us, frame));
        false
    }

    /// Takes the newest decoded frame, leaving the queue empty.
    pub fn take(&mut self) -> Option<(u64, T)> {
        self.slot.take()
    }

    /// Current occupancy (`0` or `1`).
    pub fn len(&self) -> usize {
        usize::from(self.slot.is_some())
    }

    /// Whether no frame is currently queued.
    pub fn is_empty(&self) -> bool {
        self.slot.is_none()
    }

    /// Total frames dropped due to stale eviction or out-of-order arrival.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// Returns true for VideoToolbox `OSStatus` codes indicating that iOS/macOS invalidated the
/// active decompression session (`kVTInvalidSessionErr = -12903`,
/// `kVTVideoDecoderMalfunctionErr = -12911`).
pub const fn is_vt_session_invalidated(status: i32) -> bool {
    matches!(status, -12903 | -12911)
}

/// Apple `VTDecompressionSession` FFI wrapper (`src/stream/macos_vt.m`).
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod native {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use super::{
        VtCodec, VtColorInfo, VtPixelFormat, ZeroReorderQueue, annex_b_to_length_prefixed_au_into,
        extract_av1c_config, extract_h264_parameter_sets, extract_hevc_parameter_sets,
        is_vt_session_invalidated, strip_av1_temporal_delimiters_into,
    };

    /// Failure submitting an access unit to `VTDecompressionSessionDecodeFrame`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum VtDecodeError {
        /// Annex-B bitstream framing/conversion error before calling VideoToolbox.
        Bitstream(&'static str),
        /// Synchronous `OSStatus` returned by `VTDecompressionSessionDecodeFrame`.
        Status(i32),
    }

    impl VtDecodeError {
        /// True when VideoToolbox reported an invalidated or malfunctioning session.
        pub const fn is_session_invalidated(&self) -> bool {
            matches!(self, Self::Status(status) if is_vt_session_invalidated(*status))
        }
    }

    impl std::fmt::Display for VtDecodeError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Bitstream(msg) => f.write_str(msg),
                Self::Status(status) => {
                    write!(f, "VTDecompressionSessionDecodeFrame status {status}")
                }
            }
        }
    }

    /// `kVTDecodeInfo_FrameDropped` (`1 << 1`) from `<VideoToolbox/VTErrors.h>`.
    const VT_DECODE_INFO_FRAME_DROPPED: u32 = 1 << 1;

    type VtOutputCallback = unsafe extern "C" fn(
        ctx: *mut c_void,
        pixel_buffer: *mut c_void,
        pts_us: u64,
        status: i32,
        info_flags: u32,
    );

    unsafe extern "C" {
        fn nj_vt_create_h264(
            sps: *const *const u8,
            sps_sizes: *const usize,
            sps_count: usize,
            pps: *const *const u8,
            pps_sizes: *const usize,
            pps_count: usize,
            pixel_format: u32,
            require_hw: bool,
            cb: VtOutputCallback,
            cb_ctx: *mut c_void,
        ) -> *mut c_void;

        fn nj_vt_create_hevc(
            vps: *const *const u8,
            vps_sizes: *const usize,
            vps_count: usize,
            sps: *const *const u8,
            sps_sizes: *const usize,
            sps_count: usize,
            pps: *const *const u8,
            pps_sizes: *const usize,
            pps_count: usize,
            pixel_format: u32,
            require_hw: bool,
            cb: VtOutputCallback,
            cb_ctx: *mut c_void,
        ) -> *mut c_void;

        fn nj_vt_create_av1(
            width: i32,
            height: i32,
            av1c: *const u8,
            av1c_len: usize,
            pixel_format: u32,
            require_hw: bool,
            cb: VtOutputCallback,
            cb_ctx: *mut c_void,
        ) -> *mut c_void;

        fn nj_vt_decode(session: *mut c_void, data: *const u8, len: usize, pts_us: u64) -> i32;
        fn nj_vt_retain_pixel_buffer(pixel_buffer: *mut c_void) -> *mut c_void;
        fn nj_vt_pixel_buffer_size(pixel_buffer: *mut c_void, width: *mut i32, height: *mut i32);
        fn nj_vt_pixel_buffer_clean_rect(
            pixel_buffer: *mut c_void,
            width: *mut i32,
            height: *mut i32,
        );
        fn nj_vt_pixel_buffer_color(
            pixel_buffer: *mut c_void,
            color_space: *mut i32,
            color_range: *mut i32,
            color_trc: *mut i32,
            ten_bit: *mut i32,
            pixel_format: *mut u32,
        );
        fn nj_vt_release_pixel_buffer(pixel_buffer: *mut c_void);
        fn nj_vt_destroy(session: *mut c_void);
    }

    /// Retained `CVPixelBufferRef` owned by Rust; releases via `CFRelease` on drop.
    pub struct RetainedPixelBuffer {
        raw: *mut c_void,
    }

    // SAFETY: CoreVideo `CVPixelBufferRef` is thread-safe for ownership transfer and `CFRelease`.
    unsafe impl Send for RetainedPixelBuffer {}

    impl RetainedPixelBuffer {
        /// Returns the raw `CVPixelBufferRef` pointer for Metal/AVSampleBufferDisplayLayer handoff.
        pub fn as_ptr(&self) -> *mut c_void {
            self.raw
        }

        /// Retains an additional reference to the underlying `CVPixelBufferRef`.
        pub fn clone_ref(&self) -> Self {
            // SAFETY: `self.raw` is a live retained `CVPixelBufferRef`.
            let raw = unsafe { nj_vt_retain_pixel_buffer(self.raw) };
            Self { raw }
        }

        /// Coded width and height of the underlying `CVPixelBufferRef`.
        pub fn size(&self) -> (i32, i32) {
            let (mut width, mut height) = (0, 0);
            // SAFETY: `self.raw` is a live retained `CVPixelBufferRef` and outputs are valid locals.
            unsafe { nj_vt_pixel_buffer_size(self.raw, &mut width, &mut height) };
            (width, height)
        }

        /// Visible clean aperture dimensions from `CVImageBufferGetCleanRect`, if positive.
        pub fn clean_size(&self) -> Option<(i32, i32)> {
            let (mut width, mut height) = (0, 0);
            // SAFETY: `self.raw` is a live retained `CVPixelBufferRef` and outputs are valid locals.
            unsafe { nj_vt_pixel_buffer_clean_rect(self.raw, &mut width, &mut height) };
            (width > 0 && height > 0).then_some((width, height))
        }

        /// Per-buffer CoreVideo facts (`YCbCrMatrix`, `TransferFunction`, `ColorPrimaries`,
        /// pixel-format full-vs-video range / bit depth, and the buffer's actual pixel format).
        pub fn color_info(&self) -> VtColorInfo {
            let (mut color_space, mut color_range, mut color_trc, mut ten_bit) = (0, 0, 0, -1);
            let mut pixel_format = 0u32;
            // SAFETY: `self.raw` is a live retained `CVPixelBufferRef` and outputs are valid locals.
            unsafe {
                nj_vt_pixel_buffer_color(
                    self.raw,
                    &mut color_space,
                    &mut color_range,
                    &mut color_trc,
                    &mut ten_bit,
                    &mut pixel_format,
                );
            }
            VtColorInfo {
                color_space,
                color_range,
                color_trc,
                ten_bit: (ten_bit >= 0).then_some(ten_bit),
                pixel_format,
            }
        }
    }

    impl Drop for RetainedPixelBuffer {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `raw` was retained by `nj_vt_*` output callback for this owner.
                unsafe { nj_vt_release_pixel_buffer(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }

    type OutputSink = Box<dyn Fn(u64, RetainedPixelBuffer) + Send + Sync>;

    struct CallbackState {
        queue: Mutex<ZeroReorderQueue<RetainedPixelBuffer>>,
        last_error: Mutex<Option<i32>>,
        dropped_frames: AtomicU64,
        sink: Option<OutputSink>,
    }

    unsafe extern "C" fn on_vt_output(
        ctx: *mut c_void,
        pixel_buffer: *mut c_void,
        pts_us: u64,
        status: i32,
        info_flags: u32,
    ) {
        if ctx.is_null() {
            if !pixel_buffer.is_null() {
                // SAFETY: release unmatched retained buffer.
                unsafe { nj_vt_release_pixel_buffer(pixel_buffer) };
            }
            return;
        }
        // SAFETY: `ctx` is an `Arc::as_ptr` kept alive by `VtSession` until `nj_vt_destroy`
        // completes `VTDecompressionSessionWaitForAsynchronousFrames` and invalidates the session.
        let state = unsafe { &*(ctx as *const CallbackState) };
        if status == 0 && pixel_buffer.is_null() && (info_flags & VT_DECODE_INFO_FRAME_DROPPED) != 0
        {
            // Real-time frame drop reported with `noErr`: session is still responsive.
            state.dropped_frames.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if status != 0 || pixel_buffer.is_null() {
            if let Ok(mut err) = state.last_error.lock() {
                *err = Some(if status != 0 { status } else { -1 });
            }
            if !pixel_buffer.is_null() {
                // SAFETY: release buffer on error status.
                unsafe { nj_vt_release_pixel_buffer(pixel_buffer) };
            }
            return;
        }
        let retained = RetainedPixelBuffer { raw: pixel_buffer };
        if let Some(sink) = &state.sink {
            sink(pts_us, retained);
        } else if let Ok(mut queue) = state.queue.lock() {
            let _ = queue.push(pts_us, retained);
        }
    }

    /// Live `VTDecompressionSession` handle paired with a depth-1 zero-reorder output slot
    /// or a direct callback sink for immediate async handoff.
    pub struct VtSession {
        raw: *mut c_void,
        codec: VtCodec,
        state: Arc<CallbackState>,
        scratch: Vec<u8>,
    }

    // SAFETY: `VtSession` serializes calls on the decoder thread; the async callback only locks
    // `state`.
    unsafe impl Send for VtSession {}

    impl VtSession {
        /// Creates a direct VideoToolbox session from an initial IDR/keyframe bitstream.
        pub fn from_keyframe(
            codec: VtCodec,
            width: i32,
            height: i32,
            bitstream: &[u8],
            pixel_format: VtPixelFormat,
            require_hw: bool,
        ) -> Result<Self, String> {
            Self::from_keyframe_with_sink(
                codec,
                width,
                height,
                bitstream,
                pixel_format,
                require_hw,
                None,
            )
        }

        /// Creates a direct VideoToolbox session that hands each decoded `CVPixelBufferRef`
        /// directly to `sink` on VideoToolbox's async callback thread when provided.
        pub fn from_keyframe_with_sink(
            codec: VtCodec,
            width: i32,
            height: i32,
            bitstream: &[u8],
            pixel_format: VtPixelFormat,
            require_hw: bool,
            sink: Option<OutputSink>,
        ) -> Result<Self, String> {
            let state = Arc::new(CallbackState {
                queue: Mutex::new(ZeroReorderQueue::default()),
                last_error: Mutex::new(None),
                dropped_frames: AtomicU64::new(0),
                sink,
            });
            let ctx = Arc::as_ptr(&state) as *mut c_void;
            let fourcc = pixel_format.fourcc();
            let raw = match codec {
                VtCodec::H264 => {
                    let sets = extract_h264_parameter_sets(bitstream);
                    if !sets.is_complete() {
                        return Err("H.264 keyframe missing SPS/PPS parameter sets".into());
                    }
                    let sps_ptrs: Vec<*const u8> = sets.sps.iter().map(|v| v.as_ptr()).collect();
                    let sps_lens: Vec<usize> = sets.sps.iter().map(Vec::len).collect();
                    let pps_ptrs: Vec<*const u8> = sets.pps.iter().map(|v| v.as_ptr()).collect();
                    let pps_lens: Vec<usize> = sets.pps.iter().map(Vec::len).collect();
                    // SAFETY: pointer slices remain valid for the duration of `nj_vt_create_h264`;
                    // `state` outlives `raw` because `Drop` destroys `raw` first.
                    unsafe {
                        nj_vt_create_h264(
                            sps_ptrs.as_ptr(),
                            sps_lens.as_ptr(),
                            sps_ptrs.len(),
                            pps_ptrs.as_ptr(),
                            pps_lens.as_ptr(),
                            pps_ptrs.len(),
                            fourcc,
                            require_hw,
                            on_vt_output,
                            ctx,
                        )
                    }
                }
                VtCodec::Hevc => {
                    let sets = extract_hevc_parameter_sets(bitstream);
                    if !sets.is_complete() {
                        return Err("HEVC keyframe missing VPS/SPS/PPS parameter sets".into());
                    }
                    let vps_ptrs: Vec<*const u8> = sets.vps.iter().map(|v| v.as_ptr()).collect();
                    let vps_lens: Vec<usize> = sets.vps.iter().map(Vec::len).collect();
                    let sps_ptrs: Vec<*const u8> = sets.sps.iter().map(|v| v.as_ptr()).collect();
                    let sps_lens: Vec<usize> = sets.sps.iter().map(Vec::len).collect();
                    let pps_ptrs: Vec<*const u8> = sets.pps.iter().map(|v| v.as_ptr()).collect();
                    let pps_lens: Vec<usize> = sets.pps.iter().map(Vec::len).collect();
                    // SAFETY: pointer slices remain valid during session creation; `state` outlives `raw`.
                    unsafe {
                        nj_vt_create_hevc(
                            vps_ptrs.as_ptr(),
                            vps_lens.as_ptr(),
                            vps_ptrs.len(),
                            sps_ptrs.as_ptr(),
                            sps_lens.as_ptr(),
                            sps_ptrs.len(),
                            pps_ptrs.as_ptr(),
                            pps_lens.as_ptr(),
                            pps_ptrs.len(),
                            fourcc,
                            require_hw,
                            on_vt_output,
                            ctx,
                        )
                    }
                }
                VtCodec::Av1 => {
                    let av1c = extract_av1c_config(bitstream)
                        .ok_or_else(|| "AV1 keyframe missing Sequence Header OBU".to_owned())?;
                    let av1_width = i32::try_from(av1c.max_frame_width)
                        .ok()
                        .filter(|&w| w > 0)
                        .unwrap_or(width);
                    let av1_height = i32::try_from(av1c.max_frame_height)
                        .ok()
                        .filter(|&h| h > 0)
                        .unwrap_or(height);
                    // SAFETY: `av1c.bytes` stays alive across `nj_vt_create_av1`; `state` outlives `raw`.
                    unsafe {
                        nj_vt_create_av1(
                            av1_width,
                            av1_height,
                            av1c.bytes.as_ptr(),
                            av1c.bytes.len(),
                            fourcc,
                            require_hw,
                            on_vt_output,
                            ctx,
                        )
                    }
                }
            };
            if raw.is_null() {
                return Err(format!("VTDecompressionSessionCreate failed for {codec:?}"));
            }
            Ok(Self {
                raw,
                codec,
                state,
                scratch: Vec::new(),
            })
        }

        /// Submits one Annex-B (H.264/HEVC) or OBU (AV1) access unit for real-time hardware decode.
        /// Returns `Ok(false)` when the access unit carried only stripped parameter sets /
        /// temporal delimiters and did not submit a picture.
        pub fn decode(&mut self, bitstream: &[u8], pts_us: u64) -> Result<bool, VtDecodeError> {
            match self.codec {
                VtCodec::Av1 => {
                    strip_av1_temporal_delimiters_into(bitstream, &mut self.scratch);
                    if self.scratch.is_empty() {
                        return Ok(false);
                    }
                }
                VtCodec::H264 | VtCodec::Hevc => {
                    let has_vcl = annex_b_to_length_prefixed_au_into(
                        self.codec,
                        bitstream,
                        true,
                        &mut self.scratch,
                    )
                    .map_err(VtDecodeError::Bitstream)?;
                    if !has_vcl {
                        return Ok(false);
                    }
                }
            }
            // SAFETY: `self.raw` is a live session and `self.scratch` stays alive across the call.
            let status = unsafe {
                nj_vt_decode(self.raw, self.scratch.as_ptr(), self.scratch.len(), pts_us)
            };
            if status != 0 {
                return Err(VtDecodeError::Status(status));
            }
            Ok(true)
        }

        /// Takes the latest decoded `CVPixelBufferRef` from the zero-reorder queue.
        pub fn take_latest(&self) -> Option<(u64, RetainedPixelBuffer)> {
            self.state.queue.lock().ok()?.take()
        }

        /// Returns and clears the most recent asynchronous decode error status, if any.
        pub fn take_last_error(&self) -> Option<i32> {
            self.state.last_error.lock().ok()?.take()
        }

        /// Total frames reported with `kVTDecodeInfo_FrameDropped` (real-time drop, `noErr`).
        pub fn dropped_frames(&self) -> u64 {
            self.state.dropped_frames.load(Ordering::Relaxed)
        }
    }

    impl Drop for VtSession {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `nj_vt_destroy` waits for pending async callbacks and invalidates the
                // session before `self.state` is dropped.
                unsafe { nj_vt_destroy(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{VtCodec, extract_dynamic_metadata};

    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        bit_pos: usize,
    }

    impl BitWriter {
        fn write_bits(&mut self, value: u32, count: usize) {
            for i in (0..count).rev() {
                let bit = ((value >> i) & 1) as u8;
                if self.bit_pos % 8 == 0 {
                    self.bytes.push(0);
                }
                let shift = 7 - (self.bit_pos % 8);
                *self.bytes.last_mut().expect("fresh byte") |= bit << shift;
                self.bit_pos += 1;
            }
        }

        fn write_bool(&mut self, value: bool) {
            self.write_bits(u32::from(value), 1);
        }
    }

    /// Inserts emulation-prevention bytes the way an encoder would, so crafted RBSP
    /// payloads (long zero runs from HDR10+ targeted-luminance fields) survive Annex-B
    /// scanning.
    fn escape_rbsp(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() + 8);
        let mut zeros = 0u8;
        for &byte in raw {
            if zeros >= 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    /// One HDR10+ T.35 RBSP payload (after SEI type/size framing) in FFmpeg's field order:
    /// extra-window geometry, targeted luminance + flag, optional targeted-peak matrix,
    /// then the first window's MaxSCL triple.
    fn hdr10plus_payload(
        num_windows: u32,
        targeted_matrix: Option<(u32, u32)>,
        maxscl: [u32; 3],
    ) -> Vec<u8> {
        let mut bits = BitWriter::default();
        bits.bytes
            .extend_from_slice(&[0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04, 0x01]);
        bits.bit_pos = 7 * 8;
        bits.write_bits(num_windows, 2);
        for _ in 1..num_windows {
            bits.write_bits(100, 16); // window_upper_left_corner_x
            bits.write_bits(120, 16); // window_upper_left_corner_y
            bits.write_bits(500, 16); // window_lower_right_corner_x
            bits.write_bits(520, 16); // window_lower_right_corner_y
            bits.write_bits(300, 16); // center_of_ellipse_x
            bits.write_bits(320, 16); // center_of_ellipse_y
            bits.write_bits(45, 8); // rotation_angle
            bits.write_bits(200, 16); // semimajor_axis_internal_ellipse
            bits.write_bits(210, 16); // semimajor_axis_external_ellipse
            bits.write_bits(190, 16); // semiminor_axis_external_ellipse
            bits.write_bool(true); // overlap_process_option
        }
        bits.write_bits(0, 27); // targeted_system_display_maximum_luminance
        bits.write_bool(targeted_matrix.is_some());
        if let Some((rows, cols)) = targeted_matrix {
            bits.write_bits(rows, 5);
            bits.write_bits(cols, 5);
            for i in 0..rows * cols {
                bits.write_bits((i + 1) % 16, 4);
            }
        }
        for value in maxscl {
            bits.write_bits(value, 17);
        }
        bits.bytes
    }

    /// Wraps an HDR10+ payload in one prefix-SEI NAL (type 39) in an Annex-B access unit
    /// with `declared_size` as the SEI payloadSize (the real size when `None`).
    fn hdr10plus_au(payload: &[u8], declared_size: Option<u8>) -> Vec<u8> {
        let size = declared_size.unwrap_or_else(|| {
            u8::try_from(payload.len()).expect("crafted payload fits in one size byte")
        });
        let mut message = vec![0x04, size];
        message.extend_from_slice(payload);
        message.push(0x80); // rbsp_trailing_bits
        let mut au = vec![0x00, 0x00, 0x00, 0x01, 39 << 1, 0x01];
        au.extend(escape_rbsp(&message));
        au.extend_from_slice(&[0x00, 0x00, 0x01, 0x26, 0x01, 0xAF, 0x02]);
        au
    }

    #[test]
    fn hdr10plus_one_window_flag0_extracts_first_window_peak() {
        // FFmpeg maps MaxSCL raw/100000 back with 10000 * num/den: raw 9000 is 900 nits.
        let au = hdr10plus_au(&hdr10plus_payload(1, None, [4000, 9000, 2500]), None);
        assert_eq!(
            extract_dynamic_metadata(VtCodec::Hevc, &au).hdr10_plus_peak,
            Some(900.0)
        );
    }

    #[test]
    fn hdr10plus_two_windows_skips_extra_window_geometry() {
        // The 153-bit geometry of window 1 precedes the targeted fields; reading MaxSCL
        // without skipping it fabricates a peak from geometry bits.
        let au = hdr10plus_au(&hdr10plus_payload(2, None, [1000, 5000, 2000]), None);
        assert_eq!(
            extract_dynamic_metadata(VtCodec::Hevc, &au).hdr10_plus_peak,
            Some(500.0)
        );
    }

    #[test]
    fn hdr10plus_targeted_actual_peak_matrix_is_skipped() {
        // Flag set: 5-bit rows/cols plus rows*cols 4-bit values precede MaxSCL.
        let au = hdr10plus_au(
            &hdr10plus_payload(1, Some((2, 3)), [3000, 8000, 1000]),
            None,
        );
        assert_eq!(
            extract_dynamic_metadata(VtCodec::Hevc, &au).hdr10_plus_peak,
            Some(800.0)
        );
    }

    #[test]
    fn hdr10plus_truncated_payload_yields_no_peak() {
        // Physically truncated mid-MaxSCL: malformed safely to None, never a partial peak.
        let mut truncated = hdr10plus_au(&hdr10plus_payload(1, None, [4000, 9000, 2500]), None);
        let slice_at = truncated
            .windows(4)
            .position(|w| w == [0x00, 0x00, 0x01, 0x26])
            .expect("slice start code");
        truncated.truncate(slice_at - 3);
        assert_eq!(
            extract_dynamic_metadata(VtCodec::Hevc, &truncated).hdr10_plus_peak,
            None
        );

        // Declared payloadSize (8 bytes) ends mid targeted-luminance while the MaxSCL
        // bytes still follow in the stream: the bounded parser must not borrow them.
        let short = hdr10plus_au(&hdr10plus_payload(1, None, [4000, 9000, 2500]), Some(8));
        assert_eq!(
            extract_dynamic_metadata(VtCodec::Hevc, &short).hdr10_plus_peak,
            None
        );
    }
}
