# The webOS 4 media path

[Nightjar docs](index.md) › [Engineering notes](index.md#engineering-notes) · [Nightjar on LG webOS TVs](webos.md) · [Code map](code-map.md#the-webos-app)

How Nightjar plays video and sound on webOS 4 (2018 and 2019 LG TVs), why it differs from webOS 5 and later, and what was measured. To install and use the app, read [Nightjar on LG webOS TVs](webos.md).

Everything here was measured on one TV: webOS 4.10 on LG's K5LP chip (Realtek). Other webOS 4 TVs are untested.

## What webOS 4 lacks

| Need | webOS 5 and later | webOS 4 |
| --- | --- | --- |
| C library | runs a build linked against glibc 2.28 | older than 2.25: that build stops with `GLIBC_2.28 not found` |
| Opus | its own `libopus` | none on the tested TV: the package must carry one |
| Video | NDL DirectMedia v2: H.264, HEVC, AV1 | NDL v1: H.264 only, so Nightjar uses LG's Starfish pipeline (H.264, HEVC, HDR10) |
| Sound | NDL v2 PCM, up to 5.1 | NDL v1 PCM, stereo |

`protocol/build-webos.sh` therefore links against glibc 2.17, the oldest that Rust's standard library supports. The same `.ipk` is meant for every webOS version, but this build has run only on webOS 4.10. For a TV without `libopus`, build with `NIGHTJAR_WEBOS_OPUS` pointing at one for 32-bit ARM soft-float, such as the `libopus.so.0` in moonlight-tv's package.

## How it fits in

`ndl.rs` opens the TV's NDL library at run time. If that library has no `NDL_DirectMediaLoad`, it is the first version, and `starfish.rs` fills the same call table (`Api`). The rest of the app calls `Ndl` and does not know which path is below it.

| Step | Library | In `starfish.rs` |
| --- | --- | --- |
| Load the pipeline | Starfish, `libplayerAPIs` | `load`, `open_player`, `load_payload` |
| Tie the picture to the app's video plane | ACB, `libAcbAPI` | `open_player`, `video_data` |
| Feed a frame | Starfish | `video_play` |
| HDR10 metadata | Starfish where it has the call, and ACB's `hdrType` | `set_hdr_info`, `video_data` |
| Sound | NDL v1 | `audio_play` |
| Delay for the statistics | Starfish's frame-ready event | `player_event`, `take_delay` |

Starfish is a C++ class, so its methods are opened by their mangled names. The pair of Starfish video and NDL v1 audio is the one moonlight-tv runs on webOS 4.

The app asks `Ndl::supports_av1` and `Ndl::multichannel` what the path can do. A stream set to AV1 falls back to Automatic and says so; sound is asked for in stereo.

## Decoder delay on Realtek chips

Realtek's pipeline holds frames back, which is delay the player feels. Nightjar recognises the K3LP and K5LP chips by the kernel's release name and does this only there:

- **The parser holds one frame** until it sees the next one begin. An access unit delimiter after each frame tells it at once.
- **The HEVC decoder holds one more.** Of the NAL units a stream may carry, only an end of sequence before that delimiter makes it let go.
- **H.264 goes through LG's AirPlay transport**, the only one that turns on that decoder's low-delay mode. The transport refuses HEVC. If it fails to load, Nightjar uses the normal one.

Decoder alone, outside the app:

| Stream | Before | After |
| --- | --- | --- |
| HEVC 4K60 | 36 ms | 19 ms |
| H.264 1080p60, low-delay mode | 43 ms | 10 ms |

In the app, a 65-minute 4K60 HEVC HDR10 stream averaged 29 ms from a frame fed to its picture decoded, against about 60 ms before, with no frame refused. That figure is **TV, to decoded picture** in Statistics; the picture's wait for the screen comes after it.

**The trade-off:** the HEVC standard wants a key frame after an end of sequence. This decoder plays on without one and reports nothing corrupted, but another chip may not. If HEVC breaks up on a new TV, remove the end of sequence from `Codec::frame_end` first and keep the delimiter.

## `/dev/rtkmem` and the app's sandbox

On K3LP and K5LP the pipeline maps video memory through `/dev/rtkmem`. webOS's sandbox for sideloaded apps can leave that device out. Starfish then never returns from its load and NDL's sound output crashes, so `video_memory_blocked` checks first and Nightjar refuses the stream with "webOS keeps this app from the video decoder (/dev/rtkmem is blocked)".

Nightjar cannot add the device itself. On a rooted TV, its owner can create the same node inside the app's sandbox, `/var/palm/jail/com.butterpollo.nightjar/dev/`, with the numbers, owner and mode that `ls -ln /dev/rtkmem` shows on that TV. This lets the app reach the chip's video memory directly, so give it to this app only.

## Known limits

- **H.264 at 4K** is limited to 30 fps on the tested TV; use HEVC for 4K60. The TV's own table allows up to 50 Mbps.
- **The screen's refresh rate can change** while a game runs below the stream's frame rate. The decoder works the rate out again every 32 frames from their arrival times, and the panel follows, with a few frames skipped at each change.
- **No AV1 and no surround.**
- **No delay statistic for H.264** over the AirPlay transport, which does not report decoded pictures.

## Tests

The unit tests in `starfish.rs` cover the transport choice, the frame endings, the delay sums and the messages sent to LG's libraries. [The webOS 4 workflow](../.github/workflows/webos4.yml) runs them on Linux and builds the package. Built for the TV's target, they also run on a TV, with the app's data folder pointed elsewhere by `NIGHTJAR_DATA_DIR`. The pipeline itself runs only inside the installed app, so picture and delay are checked with a real stream and `nightjar.log` (lines starting with `starfish:`).
