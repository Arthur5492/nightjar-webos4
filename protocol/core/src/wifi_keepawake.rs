//! Opt-in Wi-Fi radio keep-awake datagrams on the video UDP socket.
//!
//! Aggressive mobile Wi-Fi power savers (such as Scheduled PM) can classify a bursty
//! low-bitrate stream as non-real-time and force 40+ ms sleep cycles even while a
//! low-latency Wi-Fi lock is held. Filling idle gaps on the video UDP socket with a tiny
//! 4-byte sentinel keeps the downlink active without stretching real video frames or
//! adding latency to the default path.
//!
//! The sentinel is shorter than RTP's 12-byte header (and far shorter than an encrypted
//! video header), so receivers discard it before decryption, FEC, or arrival feedback,
//! and hosts emit it only when a client explicitly opts in via RTSP ANNOUNCE or live
//! through Stream Doctor.

/// Serverinfo element advertising Wi-Fi keep-awake support, in decimal version.
pub const SERVERINFO_FIELD: &str = "WifiKeepAwakeVersion";
/// Current serverinfo version for [`SERVERINFO_FIELD`].
pub const SERVERINFO_VERSION: u8 = 1;
/// DESCRIBE attribute advertising Wi-Fi keep-awake support (`a=x-rl-video.wifiKeepAwake:1`).
pub const DESCRIBE_ATTRIBUTE: &str = "x-rl-video.wifiKeepAwake";
/// ANNOUNCE attribute requesting idle-gap keep-awake in milliseconds
/// (`a=x-rl-video[0].wifiKeepAwake:2`). `0` or absent disables it.
pub const ANNOUNCE_ATTRIBUTE: &str = "x-rl-video[0].wifiKeepAwake";

/// Fixed 4-byte UDP sentinel emitted on the video socket during idle gaps.
/// Distinct from Moonlight's 4-byte `"PING"` and shorter than the 12-byte RTP header.
pub const DATAGRAM: [u8; 4] = *b"RLKA";

/// Default gap-fill interval in milliseconds (500 pps ceiling during complete silence,
/// 0 pps whenever real video packets arrive more often than every 2 ms).
pub const DEFAULT_INTERVAL_MS: u16 = 2;
/// Shortest interval a host will honour (bounds packet rate at 500 pps).
pub const MIN_INTERVAL_MS: u16 = 2;
/// Longest interval a host will honour before clamping.
pub const MAX_INTERVAL_MS: u16 = 10;

/// Whether `datagram` is a Wi-Fi keep-awake sentinel.
#[inline]
pub fn is_datagram(datagram: &[u8]) -> bool {
    datagram == DATAGRAM
}

/// Normalises a client-requested interval in milliseconds: `0` keeps keep-awake off, while
/// any nonzero request clamps into [`MIN_INTERVAL_MS`]`..=`[`MAX_INTERVAL_MS`].
#[inline]
pub const fn clamp_interval_ms(raw: u32) -> u16 {
    if raw == 0 {
        0
    } else if raw < MIN_INTERVAL_MS as u32 {
        MIN_INTERVAL_MS
    } else if raw > MAX_INTERVAL_MS as u32 {
        MAX_INTERVAL_MS
    } else {
        raw as u16
    }
}

/// Whether a DESCRIBE attribute value advertises keep-awake support (`>= 1`).
pub fn parse_describe(value: &str) -> bool {
    value
        .trim()
        .parse::<u32>()
        .is_ok_and(|version| version >= u32::from(SERVERINFO_VERSION))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_is_shorter_than_rtp_and_distinct_from_ping() {
        assert_eq!(DATAGRAM.len(), 4);
        assert!(DATAGRAM.len() < 12);
        assert_ne!(&DATAGRAM, b"PING");
        assert!(is_datagram(b"RLKA"));
        assert!(!is_datagram(b"PING"));
        assert!(!is_datagram(b"RLKA!"));
        assert!(!is_datagram(b"RLK"));
        assert!(!is_datagram(b""));
    }

    #[test]
    fn interval_clamping_keeps_zero_and_bounds_nonzero() {
        assert_eq!(clamp_interval_ms(0), 0);
        assert_eq!(clamp_interval_ms(1), MIN_INTERVAL_MS);
        assert_eq!(clamp_interval_ms(2), 2);
        assert_eq!(clamp_interval_ms(5), 5);
        assert_eq!(clamp_interval_ms(10), 10);
        assert_eq!(clamp_interval_ms(11), MAX_INTERVAL_MS);
        assert_eq!(clamp_interval_ms(u32::MAX), MAX_INTERVAL_MS);
    }

    #[test]
    fn describe_parser_accepts_version_one_or_higher() {
        assert!(parse_describe("1"));
        assert!(parse_describe(" 2 "));
        assert!(!parse_describe("0"));
        assert!(!parse_describe("-1"));
        assert!(!parse_describe(""));
        assert!(!parse_describe("yes"));
    }
}
