# Nightjar on Apple TV

[Nightjar docs](index.md) › [Get started](index.md#get-started) · [Building](building.md) · [Code map](code-map.md) · [iOS and iPadOS](ios.md)

Nightjar runs on Apple TV 4K with tvOS 17 or later. It is the iOS app built for tvOS: the same Rust client, VideoToolbox and Metal video path and Obsidian Ruby interface, with the TV layout that Android TV and webOS use. You install it as an `.ipa` with Sideloadly, Xcode or another tool that re-signs apps for Apple TV.

## What it does

- **The TV interface:** Home, PCs and Settings in the TV layout, sized for the screen and kept inside the TV's safe area, with focus moving by row and column.
- **Siri Remote:** the clickpad moves focus, **Select** opens and **Hold Select** shows more options, **Back** (Menu) goes back, and **Play/Pause** opens the Control Center during a stream. The button hints follow whatever was pressed last: the remote, a controller or a keyboard.
- **Controllers:** controllers with an extended gamepad profile (Xbox, DualSense, DualShock 4, MFi) through Apple's `GameController` framework via SDL3. The Siri Remote drives Nightjar only and never reaches the PC as a controller. Hints and Control Center buttons use the glyphs of the controller in hand.
- **Streaming:** the iPhone's video path (VideoToolbox into Metal) and audio through `AVAudioSession`. PyroWave decodes on the processor, as on iPhone.
- **Settings and pairing:** every section is listed in the TV's side list, without the More settings fold. Text fields open the tvOS keyboard only when you select them. Settings, paired PCs and the client identity survive tvOS clearing the app's cache (see below).
- **Not on Apple TV:** touch controls and the on-screen controller, the microphone, clipboard and file sharing, USB forwarding, device haptics and motion, battery and mobile data rows, and opening web links (Nightjar shows the address instead).

## Where settings are kept

tvOS gives apps no lasting storage of their own: Application Support is refused, and Library/Caches can be cleared when the Apple TV runs short of space. Nightjar keeps its files in `Library/Caches/Nightjar` and a copy of each in `NSUserDefaults`, with the client identity in the Keychain, and restores any that are missing at start. Paired PCs therefore stay paired when tvOS clears the cache.

## Build the .ipa

On macOS with Xcode and its tvOS platform, and Python 3.10+. `aarch64-apple-tvos` is a tier 3 Rust target without a prebuilt standard library, so the build uses a nightly toolchain with `rust-src` and `-Zbuild-std`:

```sh
brew install cmake meson ninja pkg-config
xcodebuild -downloadPlatform tvOS
rustup toolchain install nightly --profile minimal --component rust-src
cd protocol
python3 desktop/package-ios.py --tvos --ipa
# target/aarch64-apple-tvos/release/Nightjar-<version>-tvos-arm64.ipa
```

`NIGHTJAR_TVOS_TOOLCHAIN` picks another toolchain than `nightly`. `desktop-media/ios-deps.sh` builds the same static libraries as for iOS, for `appletvos`. The `.ipa` is unsigned and carries Xcode's `DT*` platform keys in `Info.plist`, which re-signing tools read to request an Apple TV provisioning profile. [The iOS workflow](../.github/workflows/ios.yml) builds it in its `tvos` job.

## Troubleshooting

- **No PCs appear:** add the PC by its address under **Add PC**; Nightjar also browses `_nvstream._tcp` over Bonjour.
- **The re-signing tool says the team has no devices:** the tool did not see an Apple TV app. Check that `Info.plist` in the `.ipa` has `DTPlatformName` `appletvos`.
