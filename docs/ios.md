# Nightjar on iOS and iPadOS

[Nightjar docs](index.md) › [Get started](index.md#get-started) · [Building](building.md) · [Code map](code-map.md)

Nightjar runs as a native app on iPhone and iPad with iOS / iPadOS 16 or later. It is built directly on Nightjar's unified Rust client and Apple media engine (`nightjar-core`, `nightjar-policy`, `nightjar-desktop-media`, `nightjar-desktop-ui`), streaming from PCs running Sunshine, Apollo, Vibepollo, Rubylight or another Moonlight-compatible host. You install it as an `.ipa` via AltStore, SideStore, Sideloadly or Xcode.

## What it does

The iOS and iPadOS app runs the same Obsidian Ruby interface, Rust streaming engine and Apple VideoToolbox + Metal pipeline as Nightjar for macOS, combined with Nightjar's mobile touch and on-screen controls:

- **PCs and library:** discovery over mDNS (`_nvstream._tcp`), manual addresses, IPv6, Wake-on-LAN, away wake relay, PIN / one-time PIN / camera QR pairing (`rubylight://` links), Home with cover art, Continue playing, store shelves, Host Hub Sync, per-PC / per-game settings and profiles, network-aware cellular/metered bitrate cap (`NWPathMonitor`), and Rubylight host power controls and one-tap updates.
- **Video and display:** hardware H.264, HEVC and AV1 decoding through VideoToolbox into zero-copy Metal surfaces (`CVPixelBuffer` / `IOSurface`), Metal shaders for packed YUV 4:4:4, FSR 1 and SGSR 1, MetalFX spatial upscaling on supported Apple GPUs, HDR10 / EDR output with optional max-brightness boost during HDR streams, ProMotion up to 120 Hz with `CADisplayLink` phase-lock timing, safe-area fit around the Dynamic Island / notch / home indicator, manual picture position, pinch-to-zoom and pan, and per-stream orientation lock / 180° flip. PyroWave runs on the Rust CPU decoder with Metal wavelet presentation.
- **Audio and haptics:** stereo, 5.1 and 7.1 Opus audio over `AVAudioSession` (with automatic route-change and interruption recovery), Couch Party Audio mixing, per-game PC speaker routing, microphone forwarding with echo cancellation (`AVAudioSession` PlayAndRecord + Bluetooth HFP toggle), device Taptic Engine rumble fallback (`CoreHaptics`), tactile feedback for on-screen controls, and client-side Audio-to-Haptics DSP.
- **Touch, controllers, keyboard and Apple Pencil:**
  - **Six touch modes:** Trackpad (relative with glide), Touchpad, Direct mouse, Local cursor (zero-latency host cursor shapes & position sync), Native multi-touch, and Off, plus configurable 3-finger and 4-finger tap gestures.
  - **Sculpted on-screen controller:** full virtual gamepad with an in-stream layout editor (drag/resize/hide controls, separate landscape and portrait layouts saved to disk, auto-hide when a physical controller connects, opaque/opacity/scale/glyph/stick-mode settings).
  - **On-screen PC keyboard & system keyboard:** a built-in PC keyboard (Esc, F1–F12, arrows, sticky modifiers) alongside iOS's native soft keyboard that follows host text fields and adjusts for keyboard occlusion.
  - **Physical controllers, mouse/trackpad and Apple Pencil:** MFi, PlayStation DualSense / DualShock 4, Xbox and Nintendo controllers via Apple's `GameController` framework (through SDL3), optional `CoreMotion` device gyro fallback for telescopic controllers without an IMU, iPadOS Magic Keyboard trackpad gestures and external keyboards, and Apple Pencil pressure, tilt and double-tap support.
- **Control Center and sharing:** the 4-tab Obsidian Ruby Control Center (docked on iPad / landscape, bottom sheet on portrait iPhone) with quick tiles for Keyboard, PC keyboard, Touch mode, On-screen controls, Layout editor, Reset zoom, Flip screen and Audio-to-haptics, plus an optional draggable Floating Orb button, Quick Suspend, Instant Replay, Guests, Stream Doctor, bidirectional text and PNG image clipboard (`UIPasteboard` guarded by `changeCount` to avoid iOS paste banners), files and shared folders.
- **iPhone Duo:** opening or closing the phone moves the stream between the outer and inner screens. A stream at the screen's own resolution keeps the inner screen's size on both, so nothing is asked of the PC and there is no break, and the picture, safe area, HDR headroom and touch mapping follow the screen it is on. Its layouts are its own: the destinations stand in a rail at the side, in the camera's strip on the outer screen and at the right edge on the inner one (or the left, with Side bar position in Settings › App) with Back under it, and Home held sideways has two columns with the fold between them. Standing half open in portrait, the game fills the pane above the fold, and the pane below it becomes the on-screen controller while no physical one is connected, with the menu button, the statistics and the Control Center; half open in landscape the picture keeps the whole screen and the Control Center opens right of the fold. Build with Xcode 27.1 or later (iOS 27.1 SDK) for the full screen on iPhone Duo.
- **Not on iOS:** USB device forwarding (iOS sandboxes raw USB access), DualSense Bluetooth speaker audio, desktop window modes, and desktop auto-start.

## Install (.ipa sideloading)

Nightjar for iOS and iPadOS is distributed as an ad-hoc-signed `.ipa` (`nightjar-ios-<version>-arm64.ipa` on GitHub Releases, built locally as `Nightjar-<version>-ios-arm64.ipa`). Sideloading tools re-sign it with your Apple ID or developer certificate on install:

- **AltStore / SideStore:** download `nightjar-ios-<version>-arm64.ipa` on your iPhone or iPad, open it in AltStore or SideStore, and refresh weekly (or automatically on SideStore).
- **Sideloadly:** connect your iPhone or iPad to your computer, drop `nightjar-ios-<version>-arm64.ipa` into Sideloadly, and install.
- **Xcode:** connect your device, open **Window → Devices and Simulators**, and install an Xcode-signed `.app` / `.ipa` built from source.

On first launch, allow **Local Network** access when iOS prompts so Nightjar can discover and stream from your PC.

## Build the .ipa and Simulator .app

On macOS with Xcode 16 or later (iOS 16+ SDK), Rust stable and Python 3.10+:

```sh
brew install cmake meson ninja pkg-config
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
cd protocol

# Release device .ipa (Payload/Nightjar.app):
python3 desktop/package-ios.py --ipa
python3 desktop/tests/verify_ios_bundle.py --platform device --arch arm64 \
  target/aarch64-apple-ios/release/Nightjar-*-ios-arm64.ipa

# Debug iOS Simulator .app (Apple Silicon):
python3 desktop/package-ios.py --debug --simulator
python3 desktop/tests/verify_ios_bundle.py --platform simulator --arch arm64 \
  target/aarch64-apple-ios-sim/debug/Nightjar.app
```

- **Static native dependencies:** `desktop-media/ios-deps.sh` builds checksum-pinned static `libSDL3.a` (with Nightjar's Metal/HDR patches), `libopus.a`, `libdav1d.a` and decode-only `libavcodec.a`/`libavutil.a` (with VideoToolbox Metal-buffer patch) for `iphoneos` or `iphonesimulator`, cached under `protocol/target/ios-native/`.
- **CI verification:** [The iOS workflow](../.github/workflows/ios.yml) builds and verifies both the release `aarch64-apple-ios` `.ipa` and a simulator `.app` on macOS, boots an iPhone Simulator with `xcrun simctl`, installs and launches Nightjar, confirms it stays running cleanly, and captures a launch screenshot. Live ProMotion 120 Hz EDR, MetalFX spatial upscaling, CoreHaptics Taptic Engine feedback and physical Bluetooth/telescopic controllers require a physical iPhone or iPad to verify.

## Troubleshooting

- **Share a problem report:** open **Settings → Debug → Report a problem** (or **Open logs folder**); Nightjar opens the iOS share sheet (`UIActivityViewController`) with the redacted log/report, and exposes its Documents folder in the iOS **Files** app (`UIFileSharingEnabled`).
- **No PCs appear:** check **Settings → Privacy & Security → Local Network → Nightjar** on your iPhone or iPad, or add your PC by IP address under **Add PC**.
- **Audio stops after a call or switching Bluetooth headphones:** Nightjar listens to `AVAudioSession` interruption and route-change notifications and reopens its audio stream automatically.
- **Screen returns from background mid-stream:** Nightjar suspends Metal rendering, input, haptics and CoreMotion immediately when iOS enters the background and resumes cleanly when you switch back.
