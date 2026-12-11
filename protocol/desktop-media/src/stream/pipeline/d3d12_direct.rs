//! Native D3D12VA (H.264 only) pipeline driver (`NIGHTJAR_NATIVE_DECODER=1` only, Windows):
//! the synchronous counterpart of `vk_direct` — access units go through Phase 1's parser
//! into the Phase 3 `d3d12_decode` session, and each decoded picture is queued as
//! [`Picture::D3d12Video`] with its output lease. The session opens lazily on the first
//! parseable access unit (the SPS/PPS it needs live there, as the VT session's do), and
//! every failure — parse, open, decode, parameter-set change, stall — is an `Err` the
//! caller turns into the sticky FFmpeg fallback, never a silent decoder switch.
//!
//! The rung opens only when the presenter can show the session's pictures: the session
//! decodes on a D3D12 device created on the presenter (D3D11) device's own DXGI adapter
//! (`Session::open_on_device`), and the presenter waits the lease's fence, opens the
//! leased resource's shared handle as an `ID3D11Texture2D` on that presenter device and
//! copies slice 0 into the video texture (`upload_d3d12`). Both halves exist on Windows;
//! elsewhere this module is not compiled and no GPU decode runs.
//!
//! Opening a session creates D3D12 video objects on the adapter: that is real GPU work
//! the opt-in switch asks for, never a side effect of merely building the pipeline.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use nightjar_core::sdp::COLOR_RANGE_FULL;
use nightjar_core::session::{self, DecodeStatus, VideoSetup};
use nightjar_core::video::{Frame, FrameType};

use super::{Decoded, Shared, lock};
use crate::media::{D3d12Meta, Picture};
use crate::native_decode::d3d12_decode::{D3d12DecodeError, Session};
use crate::native_decode::{Codec, Parser};

/// Maximum time without any decoded output while frames are being submitted before
/// declaring the native session stalled and falling back to FFmpeg (the VT/Vulkan bound).
const SILENT_STALL_US: u64 = 1_500_000;

/// Arms the silent-stall clock for a submit that produced no picture (here: a
/// `PipelineFull` drop) unless it is already running: the 1.5 s bound runs from the
/// first picture-less submit, and repeated drops must not restart it or the stall
/// would never fire. Pure so the predicate is testable without a session.
fn arm_stall(since: Option<u64>, started_us: u64) -> Option<u64> {
    since.or(Some(started_us))
}

/// Whether the presenter can show native D3D12VA pictures: `upload_d3d12` in the
/// presenter waits the lease's fence, opens its shared handle on the presenter D3D11
/// device and copies slice 0 into the video texture. That branch exists on Windows
/// (this module's only platform), so — mirroring `vk_direct::presenter_wired` — the
/// rung is wired exactly where the presenting entry is.
pub(super) fn d3d12_presenter_wired() -> bool {
    const UPLOAD_D3D12_WIRED: bool = true;
    cfg!(windows) && UPLOAD_D3D12_WIRED
}

/// The native rung's pure gate: env on (the shared `NIGHTJAR_NATIVE_DECODER` switch,
/// `vk_direct::env_on`), H.264 only (the D3D12VA session opens no other codec), 8-bit
/// (the session refuses every other depth at open), not 4:4:4, unpacked, not refused
/// this stream, and a presenter that can show the session's pictures on a presenter
/// D3D11 device.
#[allow(clippy::too_many_arguments)]
pub(super) fn rung_eligible(
    env_on: bool,
    codec: Codec,
    ten_bit: bool,
    chroma444: bool,
    chroma_packing: u8,
    refused: bool,
    presenter_ready: bool,
) -> bool {
    env_on
        && codec == Codec::H264
        && !ten_bit
        && !chroma444
        && chroma_packing == 0
        && !refused
        && presenter_ready
}

/// The Phase 1 parser behind a sole-owner move: its cros-codecs SPS/PPS cache is `Rc`, so
/// the parser itself is not `Send`, but it is only ever touched through `&mut` by the one
/// decoder thread that owns it — moving the whole value transfers that sole ownership.
struct SendParser(Parser);

// SAFETY: see the type doc; no `Rc` clone is ever shared across threads.
unsafe impl Send for SendParser {}

/// A D3D12 device on the presenter D3D11 device's adapter, for
/// [`Session::open_on_device`]: the presenter's device read through its DXGI adapter
/// (the same adapter the shared-handle open later requires), never adapter 0 by guess.
///
/// # Safety
/// `raw` must be the presenting thread's live `ID3D11Device` (the pipeline's
/// `Hardware::D3d11` device), kept alive by the renderer for the stream's life.
unsafe fn d3d12_device_for_presenter(
    raw: *mut c_void,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Device, String> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D11::ID3D11Device;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
    use windows::core::{IUnknown, Interface};

    // SAFETY: Caller guarantees `raw` is the renderer's live D3D11 device.
    unsafe {
        let presenter = ID3D11Device::from_raw_borrowed(&raw)
            .ok_or("the presenter has no Direct3D 11 device to decode beside")?;
        let dxgi: IDXGIDevice = presenter
            .cast()
            .map_err(|e| format!("querying IDXGIDevice on the presenter device: {e}"))?;
        let adapter: IDXGIAdapter = dxgi
            .GetAdapter()
            .map_err(|e| format!("reading the presenter device's DXGI adapter: {e}"))?;
        let adapter_unknown: IUnknown = adapter
            .cast()
            .map_err(|e| format!("querying IUnknown on the presenter adapter: {e}"))?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter_unknown, D3D_FEATURE_LEVEL_11_0, &mut device)
            .map_err(|e| format!("creating a D3D12 device on the presenter adapter: {e}"))?;
        device.ok_or_else(|| "D3D12CreateDevice returned no device".to_owned())
    }
}

/// Live native D3D12VA decoder state owned by [`super::Decoder`]. The first access unit
/// that parses opens the session; until then non-IDR pictures are dropped asking for a
/// key frame, as the VT/Vulkan drivers' session-less states do.
pub(super) struct D3d12Direct {
    setup: VideoSetup,
    shared: Arc<Shared>,
    /// The presenter's D3D11 device (the pipeline's `Hardware::D3d11` device) to decode
    /// beside, as a raw address so this state stays `Send` like the decoder it rides on;
    /// 0 when the renderer has none, which refuses the rung at the first frame.
    d3d11: usize,
    parser: SendParser,
    session: Option<Session>,
    last_decoded_count: u64,
    stall_since_us: Option<u64>,
    said_full: bool,
}

impl D3d12Direct {
    pub(super) fn new(setup: VideoSetup, shared: Arc<Shared>, d3d11: *mut c_void) -> Self {
        let last_decoded_count = shared.counters.decoded.load(Ordering::Relaxed);
        Self {
            setup,
            shared,
            d3d11: d3d11 as usize,
            parser: SendParser(Parser::new()),
            session: None,
            last_decoded_count,
            stall_since_us: None,
            said_full: false,
        }
    }

    /// Submits one access unit. `Err(reason)` means the native path cannot run for this
    /// stream and the caller falls back to FFmpeg stickily; a picture whose output ring is
    /// fully leased is counted replaced and dropped (`Ok`, mirroring the queue it came
    /// from) — but that drop poisons the session against later non-IDR pictures, which
    /// then take the fatal path above until an IDR clears the DPB.
    pub(super) fn submit_frame(&mut self, frame: &Frame) -> Result<DecodeStatus, String> {
        let now_us = session::now_us();
        let decoded_now = self.shared.counters.decoded.load(Ordering::Relaxed);
        if decoded_now != self.last_decoded_count {
            self.last_decoded_count = decoded_now;
            self.stall_since_us = None;
        }
        if let Some(since) = self.stall_since_us
            && now_us.saturating_sub(since) >= SILENT_STALL_US
        {
            return Err("native D3D12VA produced no decoded frames within 1.5 s".into());
        }

        let started = session::now_us();
        let parsed = match self.parser.0.parse_access_unit(Codec::H264, frame.data()) {
            Ok(parsed) => parsed,
            Err(error) => {
                if self.session.is_none() && frame.frame_type != FrameType::Idr {
                    // No session yet and this is not the key frame that would open one.
                    if self.stall_since_us.is_none() {
                        self.stall_since_us = Some(started);
                    }
                    return Ok(DecodeStatus::NeedIdr);
                }
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                return Err(format!(
                    "native D3D12VA H.264 could not parse the access unit: {error}"
                ));
            }
        };
        // 8-bit 4:2:0 only: the session opens nothing else (it refuses at open), so a
        // stream outside that shape is refused here, visibly, and never copied through
        // another path.
        let eight_bit_420 = parsed.params.chroma_format_idc == 1
            && parsed.params.bit_depth_luma == 8
            && parsed.params.bit_depth_chroma == 8;
        if !eight_bit_420 {
            self.shared
                .counters
                .decode_errors
                .fetch_add(1, Ordering::Relaxed);
            return Err("native D3D12VA only decodes 8-bit 4:2:0 H.264".to_owned());
        }
        // HLG: the parsed VUI transfer is authoritative (the presenter shows HDR
        // from transfer 18 alone) and this rung's presenter treats pictures as
        // PQ/SDR — refuse HLG visibly (sticky FFmpeg fallback) instead of
        // silently tone-mapping it as PQ, mirroring the Vulkan/V4L2 rungs.
        let transfer = parsed
            .params
            .h264
            .as_ref()
            .and_then(|h264| h264.vui.as_ref())
            .filter(|vui| vui.colour_description_present_flag)
            .map(|vui| u32::from(vui.transfer_characteristics));
        if transfer == Some(18) {
            self.shared
                .counters
                .decode_errors
                .fetch_add(1, Ordering::Relaxed);
            return Err(
                "HLG native D3D12VA pictures are not yet presented; falling back".to_owned(),
            );
        }
        let sei = parsed.sei.clone();

        if self.session.is_none() {
            // The session decodes beside the presenter device, so the presenter can open
            // its pictures' shared handles on that device; without that device there is
            // nothing to present on, and the rung refuses visibly (sticky FFmpeg fallback).
            if self.d3d11 == 0 {
                return Err(
                    "native D3D12VA needs the presenter's Direct3D 11 device, which this \
                     renderer does not have"
                        .into(),
                );
            }
            // SAFETY: `d3d11` is the renderer's live D3D11 device, kept alive by the
            // renderer for the stream's life (see `d3d12_device_for_presenter`).
            let device = unsafe { d3d12_device_for_presenter(self.d3d11 as *mut c_void) }
                .map_err(|error| format!("native D3D12VA session refused: {error}"))?;
            let session = Session::open_on_device(device, &parsed.params)
                .map_err(|error| format!("native D3D12VA session refused: {error}"))?;
            eprintln!("nightjar: video decoder h264 d3d12va (direct)");
            if self.stall_since_us.is_none() {
                self.stall_since_us = Some(started);
            }
            self.session = Some(session);
        }

        let attempted = self
            .session
            .as_mut()
            .expect("opened above")
            .decode_picture(frame.data(), &parsed)
            .map_err(|error| match error {
                D3d12DecodeError::PipelineFull => DecodeFail::Full,
                other => DecodeFail::Fatal(format!("native D3D12VA decode failed: {other}")),
            });
        let lease = match attempted {
            Ok(lease) => lease,
            Err(DecodeFail::Full) => {
                // Every output resource is shown already: drop this AU (counted), next one
                // retries. The DPB was not touched (the reservation precedes marking), but
                // the session is now poisoned — the dropped AU may be a reference the DPB
                // never saw — so the next non-IDR AU is refused fatally (sticky FFmpeg
                // fallback) and only an IDR reopens the session.
                // This submit produced no picture, so it arms the silent-stall clock
                // (mirroring the Vulkan rung): if every output stays shown — the
                // presenter wedged — the 1.5 s bound falls back to FFmpeg instead of
                // dropping frames forever.
                self.stall_since_us = arm_stall(self.stall_since_us, started);
                self.shared
                    .counters
                    .replaced
                    .fetch_add(1, Ordering::Relaxed);
                if !self.said_full {
                    self.said_full = true;
                    eprintln!(
                        "nightjar: native D3D12VA: every output picture is still being shown, dropping this frame (counted, not repeated)"
                    );
                }
                return Ok(DecodeStatus::Ok);
            }
            Err(DecodeFail::Fatal(message)) => {
                self.shared
                    .counters
                    .decode_errors
                    .fetch_add(1, Ordering::Relaxed);
                return Err(message);
            }
        };

        let ready = session::now_us();
        let counters = &self.shared.counters;
        counters.decoded.fetch_add(1, Ordering::Relaxed);
        counters
            .decode_us_total
            .fetch_add(ready.saturating_sub(started), Ordering::Relaxed);
        let fps_millihz = self.shared.fps_millihz.load(Ordering::Relaxed).max(1);
        let mut timing = lock(&self.shared.decode_window);
        if timing.samples == 0 {
            timing.first_us = ready;
        }
        timing.last_us = ready;
        timing.samples += 1;
        timing.queue_us += started.saturating_sub(frame.enqueue_time_us);
        let budget_us = 2_000_000_000 / u64::from(fps_millihz);
        timing.late += u32::from(ready.saturating_sub(frame.enqueue_time_us) >= budget_us);
        drop(timing);
        self.stall_since_us = None;

        let setup = self.setup;
        let pts = (i64::from(frame.number) << 32) | i64::from(frame.rtp_timestamp);
        let (width, height) = (
            i32::try_from(parsed.params.display_width).unwrap_or(setup.width),
            i32::try_from(parsed.params.display_height).unwrap_or(setup.height),
        );
        let (coded_width, coded_height) = (
            i32::try_from(parsed.params.coded_width).unwrap_or(width),
            i32::try_from(parsed.params.coded_height).unwrap_or(height),
        );
        let visible =
            (width < coded_width || height < coded_height).then_some((width.max(0), height.max(0)));
        let meta = D3d12Meta {
            width,
            height,
            coded_width,
            coded_height,
            ten_bit: false,
            format_name: "nv12",
            pts,
            color_space: match setup.color_space {
                nightjar_core::sdp::COLORSPACE_REC_601 => 5,
                nightjar_core::sdp::COLORSPACE_REC_2020 => 9,
                _ => 1,
            },
            color_range: if setup.color_range == COLOR_RANGE_FULL {
                2
            } else {
                1
            },
            // VUI transfer when the bitstream describes colour (HLG already
            // refused above); unspecified reads through the presenter as before.
            color_trc: transfer.map_or(0, |t| t as i32),
            centred_chroma: false,
            hdr10_plus_peak: sei.hdr10_plus_peak,
            dolby_vision: sei.dolby_vision,
        };
        self.shared.queue(Decoded {
            picture: Picture::D3d12Video { lease, meta },
            setup,
            rtp: frame.rtp_timestamp,
            number: frame.number,
            receive_us: frame.receive_time_us,
            enqueue_us: frame.enqueue_time_us,
            input_us: started,
            ready_us: ready,
            host_latency: frame.host_processing_latency,
            capture_start_host_us: frame.capture_start_host_us,
            early: 0,
            first_block_us: 0,
            visible,
        });
        Ok(DecodeStatus::Ok)
    }
}

/// A decode attempt's failure, normalized so the submit tail (counted drop on a full
/// ring, sticky fallback otherwise) is one path.
enum DecodeFail {
    /// Every output resource is shown already: drop this AU (counted), next one retries.
    Full,
    Fatal(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rung_gate_needs_every_condition() {
        // (env, codec, ten_bit, chroma444, packing, refused, presenter_ready)
        let base = (true, Codec::H264, false, false, 0u8, false, true);
        assert!(
            rung_eligible(base.0, base.1, base.2, base.3, base.4, base.5, base.6),
            "all conditions met opens the rung"
        );
        assert!(
            !rung_eligible(false, base.1, base.2, base.3, base.4, base.5, base.6),
            "env off"
        );
        assert!(
            !rung_eligible(base.0, Codec::Hevc, base.2, base.3, base.4, base.5, base.6),
            "HEVC stays refused: the D3D12VA session is H.264-only this wave"
        );
        assert!(
            !rung_eligible(base.0, Codec::Av1, base.2, base.3, base.4, base.5, base.6),
            "AV1 stays refused"
        );
        assert!(
            !rung_eligible(base.0, base.1, true, base.3, base.4, base.5, base.6),
            "10-bit: the session opens 8-bit only"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, true, base.4, base.5, base.6),
            "4:4:4"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, 1, base.5, base.6),
            "packed"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, true, base.6),
            "refused this stream"
        );
        assert!(
            !rung_eligible(base.0, base.1, base.2, base.3, base.4, base.5, false),
            "presenter cannot show its pictures yet"
        );
    }

    #[test]
    fn presenter_wiring_gates_the_rung_on_its_lease_contract() {
        // Pin the presenter entry itself (via the `VideoTexture` type path: the
        // `upload` module is private to `present`, the method is `pub(crate)`), so
        // deleting `upload_d3d12` fails to compile here; also pin the lease contract
        // the presenter waits on, plus the wiring flag actually gating the rung.
        let _upload_entry = crate::stream::present::VideoTexture::upload_d3d12;
        let _lease_wait = crate::native_decode::d3d12_decode::OutputLease::wait;
        let _lease_format = crate::native_decode::d3d12_decode::OutputLease::format;
        assert!(
            d3d12_presenter_wired(),
            "this module compiles only where upload_d3d12 exists (Windows)"
        );
        assert!(
            rung_eligible(
                true,
                Codec::H264,
                false,
                false,
                0,
                false,
                d3d12_presenter_wired()
            ),
            "a wired presenter opens the rung (a D3D11 device is required at the call site)"
        );
        assert!(
            !rung_eligible(true, Codec::H264, false, false, 0, false, false),
            "an unwired presenter refuses the rung"
        );
    }

    #[test]
    fn stall_bound_is_the_shared_one_and_a_half_seconds() {
        assert_eq!(SILENT_STALL_US, 1_500_000);
    }

    #[test]
    fn a_picture_less_submit_arms_the_stall_clock_once() {
        // A PipelineFull drop (or any no-picture submit) arms the clock at its start;
        // a second drop must not restart it, or a wedged presenter would defer the
        // 1.5 s FFmpeg fallback indefinitely.
        assert_eq!(arm_stall(None, 1_000), Some(1_000));
        assert_eq!(
            arm_stall(Some(1_000), 2_500),
            Some(1_000),
            "already armed: keep"
        );
        assert_eq!(arm_stall(Some(1_000), 9_999), Some(1_000));
    }
}
