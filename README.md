<p align="center">
  <img src="docs/assets/banner.png" width="800" alt="Nightjar: low-latency game streaming from your PC">
</p>

<h3 align="center">Every PC. Every game. Every screen.</h3>

> **This is nightjar-webos4**, a fork of [RamazanKara/nightjar](https://github.com/RamazanKara/nightjar) that also runs on **LG TVs with webOS 4** (2018 and 2019), with 4K60 HEVC and HDR10. It is experimental and tested on one TV.
>
> - **Install:** this fork has no releases. [Build the `.ipk`](docs/webos.md#build-the-ipk) and install it [with webOS Dev Manager](docs/webos.md#install-with-webos-dev-manager). It takes the place of the official Nightjar on the TV, because both have the same app id; an update from the official Homebrew Channel repository replaces it in turn.
> - **How it works:** [The webOS 4 media path](docs/webos4.md).
> - **Branches:** `main` is for every webOS 4 TV. `lg-50um7360psa` adds the setup notes and tools for that one TV. `test` receives each stable release of the official Nightjar first, and reaches `main` only after a stream on a TV.
>
> The links and downloads below are the original project's.

<p align="center">
  Stream your PC to a phone, handheld, TV or computer on one shared Rust streaming engine built for immediate response, Real VRR cadence, zero-latency cursor, Frame Warp 2 and true HDR.<br>
  Free and open source. No accounts, no ads, no tracking.
</p>

<p align="center">
  <a id="download" href="https://github.com/RamazanKara/nightjar/releases/latest"><img src="docs/assets/download.svg" width="260" height="52" alt="Download Nightjar"></a>
</p>

<p align="center">
  <a href="https://play.google.com/store/apps/details?id=com.butterpollo.client"><img src="https://img.shields.io/badge/Google_Play-Download-34A853?logo=google-play&logoColor=white" alt="Get it on Google Play"></a>
  <a href="https://github.com/RamazanKara/nightjar/releases/latest"><img src="https://img.shields.io/github/v/release/RamazanKara/nightjar?label=release&color=f5b041" alt="Latest release"></a>
  <a href="https://github.com/RamazanKara/nightjar/releases"><img src="https://img.shields.io/github/downloads/RamazanKara/nightjar/total?color=f5b041" alt="Total downloads"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/github/license/RamazanKara/nightjar?color=f5b041" alt="License: GPL-3.0"></a>
</p>

<p align="center">
  <b>Android</b> · <b>Android TV</b> · <b>Fire TV</b> · <b>iOS / iPadOS</b> · <b>Windows</b> · <b>Linux</b> · <b>macOS by @chakib-belgaid </b><br>
  <sub>Works with Sunshine, Apollo, Vibepollo, Rubylight, NVIDIA GameStream and every other Moonlight-compatible host.</sub>
</p>

<div align="center">

**[Install](#install)** · [What you get](#what-you-get) · [Get started](#get-started-in-three-steps) · [Documentation](docs/index.md) · [Releases](https://github.com/RamazanKara/nightjar/releases) · [Website](https://ramazankara.github.io/nightjar/)

</div>

<p align="center">
  <a href="docs/assets/readme/nightjar-tour.mp4"><img src="docs/assets/readme/nightjar-tour.webp" width="880" alt="Nightjar with a controller: Home, its glass taking the colours of each focused cover, a game's page with Resume, then a stream with the Control Center and the on-screen controls (offline demo library and a sample scene)."></a><br>
  <sub><b>Nightjar with a controller:</b> Home, a game's page, the Control Center and the on-screen controls. <a href="docs/assets/readme/nightjar-tour.mp4">Watch it as a video</a></sub>
</p>

## What you get

<table>
  <tr>
    <td width="33%" valign="top"><h4>One Rust engine across 6 platforms</h4>Shared streaming engine on Android, Android TV, Fire TV, Windows, Linux and macOS, with per-chip decoder flags, non-blocking hand-off and custom Vulkan drivers on Snapdragon Adreno and ARM Mali / MediaTek.<br><a href="#smooth-and-it-stays-in-the-game">Latency &amp; core</a></td>
    <td width="33%" valign="top"><h4>Real VRR, Frame Warp 2 &amp; pacing</h4>Frames pace to your game’s own rhythm under VRR, Frame Warp 2 projects camera turns in 3D on the next refresh with crosshair lock, and desktop PyroWave races the beam.<br><a href="#smooth-and-it-stays-in-the-game">Smoothness</a></td>
    <td width="33%" valign="top"><h4>Stays solid on real networks</h4>Bounded adaptive bitrate, loss-aware error correction, dropout recovery, network roaming and a Stream Doctor that names what stuttered (with Android 15/16 OEM 60 Hz unlock hints).<br><a href="#smooth-and-it-stays-in-the-game">Resilience</a></td>
  </tr>
  <tr>
    <td valign="top"><h4>One library, synced across devices</h4>Every paired PC’s games on one Home with cover art, Continue playing, store shelves, Host Hub Sync for per-game profiles and covers, and Away Wake on Android and desktop.<br><a href="#one-library-for-every-pc">The library</a></td>
    <td valign="top"><h4>Obsidian Ruby 7.0 on every screen</h4>Smoked obsidian panels, pure-white TV focus rings, Auto UI scaling and controller, remote, touch or mouse control across phones, handhelds, TVs, Windows, Linux (KMS &amp; Steam Deck) and macOS Own Space.<br><a href="#at-home-on-every-screen">Screens</a></td>
    <td valign="top"><h4>Simple first, deep when needed</h4>Recommended rows that only touch their own setting, advanced options folded behind More rows, separate Controller and Mouse / Touch sections, visual previews, presets and 15 languages.<br><a href="#simple-first-every-setting-when-you-want-it">Settings</a></td>
  </tr>
  <tr>
    <td valign="top"><h4>Every format, plus Couch Party Audio</h4>H.264, HEVC, AV1 and GPU PyroWave (Apple silicon included), HDR10, HDR10+, Dolby Vision, HLG, 4:4:4, FSR/SGSR/MetalFX, 7.1.4 sound, per-game PC speaker routing and Couch Party Audio mixing.<br><a href="#the-picture-and-sound-your-setup-can-play">Picture and sound</a></td>
    <td valign="top"><h4>Zero-latency cursor, pads, touch &amp; pen</h4>Client-side cursor even in desktop Captured mouse mode, up to 16 controllers, Steam Controller (2026) direct HID, DualSense USB/BT audio &amp; haptics, mobile FPS touch zones, custom KBM buttons and stick outer dead zone.<br><a href="#every-controller-touch-and-pen">Controls</a></td>
    <td valign="top"><h4>4-tab Control Center &amp; live sharing</h4>Quick, Picture, Audio and Controls &amp; PC drawer with live bitrate, Couch Party Audio, one-tap host updates, Quick Suspend, Instant Replay, Continue here, guests, clipboard, files and automatic USB forwarding.<br><a href="#tune-it-while-you-play">Tune &amp; share</a></td>
  </tr>
</table>

Nightjar speaks the Moonlight protocol, so it works with the host you already run, and every host gets the complete Rust engine: hardware decoding tuned per chip, HDR10, surround sound, every controller, touch, mouse and keyboard, recovery and diagnostics. It unlocks richer extensions strictly from the capabilities each PC’s host advertises, never from the host’s name.

## A closer look

### One library for every PC

Home gathers the games of every paired PC, with cover art, **Continue playing**, flexible sorting (by title, last played or play time) and grouping (including installed games apart from unowned/uninstalled entries), and a page for each game showing its store, the PC it runs on, whether it is running and the exact settings the stream will use. The glass takes the colours of the cover in focus. On a TV, each store gets its own shelf, and on the desktop Home opens on a stage with the lit cover of the game to continue. Pick a game on a sleeping PC and Nightjar wakes the PC and starts it; with a supporting PC, the game's cover stays over the stream until the game is in front.

With a host that offers **Host Hub Sync** (Rubylight 7.0 and later), per-game launch profiles, SHA-256 ETag cover art and PC override summaries sync across your Android and desktop devices, stay cached locally for offline browsing, reconcile concurrent edits automatically and prompt clearly if two devices edit the same profile differently. Store shelves, Steam collections, Playnite categories, play time and the richer game pages come from the host's native library API; with any other Moonlight host, Home shows the PC’s app list. Games from any host also launch from Android TV’s home screen, Beacon, ES-DE, Daijisho, Pegasus and the desktop command line, which takes moonlight-qt’s `stream` options too, so launchers such as MoonDeck keep working.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/tv-home.webp" alt="Home on a TV: Racing Game in focus, the background in its cover's sunset colours, a Continue playing row and the Recently played row below (demo library)"><br><sub><b>Home.</b> Your games first, in the colours of the cover in focus.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/tv-game.webp" alt="A game's page on a TV, lit by the cover's sunset colours: Racing Game running on Living-room PC, with Resume, Add to favourites and Quit game, and the stream settings it will use (demo library)"><br><sub><b>A page for every game.</b> Its store, the PC it runs on, whether it is running, and the exact settings the stream will use.</sub></td>
</tr>
</table>

### At home on every screen

Nightjar 7.0 introduces the **Obsidian Ruby** interface across every form factor: smoked obsidian panels, pure-white TV focus rings, folded settings and isolated Quit game controls. Every screen works with a controller or a TV remote as well as touch, mouse and keyboard. On a handheld, Home, the library and the Control Center follow the controller, with the button for each action on screen. On a phone held upright, a game's page is a sheet under its cover. Android adds picture-in-picture, rotation, foldables, and **Safe fit** and **Picture position** to keep the picture clear of a camera cutout.

The desktop app runs natively on Windows (x86-64 and ARM64, using DXGI DirectFlip and waitable swapchains), Linux (Wayland DMA-BUF explicit syncobj, direct DRM/KMS without a desktop session, and Steam Deck Game Mode under gamescope) and macOS (Apple Silicon and Intel, with the **Own Space** window mode so three-finger swipes, Mission Control, `Cmd+Tab` and screen-sharing apps such as Discord work like any other macOS Space, while **Borderless** stays the default to span around MacBook notches).

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/handheld-home.webp" alt="Home on a handheld: Racing Game running with Resume and Favourite, a Continue playing list and the Recently played row under a glass top bar with controller button hints (demo library)"><br><sub><b>Made for handhelds.</b> Every action has its button on screen.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/desktop-home.webp" alt="Nightjar on the desktop: Home with Racing Game in progress, Resume and Quit game, and a row of cover art per store, under a top bar with Home, PCs, Settings and Help (demo library)"><br><sub><b>On the desktop too.</b> Windows, Linux and macOS, with a row per store on Home. <a href="protocol/desktop/README.md#using-nightjar">More of the desktop app</a></sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/handheld-light.webp" alt="The same Home in the Alabaster light theme: Racing Game with Resume and Favourite on a bright cover-lit backdrop (demo library)"><br><sub><b>Light, dark or OLED black.</b> Or whatever the system uses.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/desktop-all-games.webp" alt="All games on the desktop: a grid of covers with filters for Installed, Games and each store (demo library)"><br><sub><b>Every store in one place.</b> Steam, Epic Games, GOG, EA app, Ubisoft Connect, Battle.net and Xbox, filtered with one press.</sub></td>
</tr>
</table>

<p align="center">
  <img src="docs/assets/readme/phone-home.webp" width="270" alt="Home on a phone held upright: a card that says once what the automatic settings use with this PC, then Racing Game's cover with Resume above the tab bar (demo library)">
  &nbsp;&nbsp;
  <img src="docs/assets/readme/phone-game.webp" width="270" alt="A game's page on a phone held upright: the cover on its own colours and a sheet below it with Resume, Add to favourites, Quit game and the stream settings (demo library)"><br>
  <sub><b>On a phone.</b> Home says once what the automatic settings use; a game's page is a sheet under its cover.</sub>
</p>

### Simple first, every setting when you want it

Settings open on **Recommended**: **Stream smoothness**, **Picture quality**, the screen and **HDR**, each on Auto, with **Back to recommended** to reset at any time. Picking a Recommended row updates only its own option instead of resetting your custom bitrate, resolution, frame rate or codec. **Console mode** opens Nightjar straight into Home, and the desktop & TV launcher scales text and controls to your display by default (`Auto`, or `Ctrl+0` to reset). **Controller** and **Touch & keyboard** (or **Mouse & keyboard** on desktop) now have their own top-level sections, with **Stick outer dead zone (0–50%)** and **Trigger dead zone** right beside **Stick dead zone** and a live saturation preview in Controller Studio. Audio and App follow, and rarely changed options fold cleanly behind each section's **More settings** row across Android and desktop while search still finds every setting, alongside presets (**Native**, **Smooth TV**, **Wi-Fi / Away**, **Battery saver**), inline help and visual preview cards for Frame pacing, HDR, Upscaling and Video size.

Phones, TVs and computers share one settings layout, and **Interface layout** (Automatic, TV or Handheld) in every Android build gives a handheld the TV screens or a TV the touch ones. Desktop users can scroll the launcher directly by dragging a touchscreen and pick **Window** mode (`Fullscreen`, `Borderless`, `Windowed`, or macOS `Own Space`). Settings can differ per PC and per game, with profiles that switch by network (mobile data, home Wi-Fi or other Wi-Fi) or follow the screen you play on. Nightjar comes in 15 languages, with high contrast, reduced motion and screen reader support.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/desktop-settings.webp" alt="Settings on the desktop, on the Recommended page: visual preview cards for HDR, pacing and upscaling above Stream smoothness, Picture quality, HDR and Console mode (demo data)"><br><sub><b>Visual settings previews.</b> See what HDR, frame pacing and upscaling choices do right on Recommended.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/desktop-controls.webp" alt="Controls settings on the desktop: the visual Controller Studio hardware diagram and stick deadzone response curve above button layout, rumble, gyro and touchpad options (demo data)"><br><sub><b>Controller Studio.</b> Visual hardware diagram and live stick deadzone curve for Xbox, PlayStation, Nintendo and Steam Deck pads.</sub></td>
</tr>
</table>

### Smooth, and it stays in the game

Every Nightjar client runs the same Rust streaming engine (`nightjar-core`) with **Decoder priority for receiving** on by default, non-blocking decode input hand-off (a momentary decoder hiccup never stalls the receive path), and automatic per-chip low-latency probing tuned for Snapdragon, MediaTek, Exynos, Tensor, Tegra and Amlogic decoders. Frames pace to your display's refresh rate, including direct VideoToolbox + Metal presentation on macOS with ProMotion and `CADisplayLink` phase-lock vblank timing (macOS 14+). Hosts that support phase lock receive latch reports so frames arrive right before scanout, and Android TVs automatically detect dead frame callbacks or compositor stutter (`CompositorWatch`) and engage the imperceptible keepalive to recover.

- **Stays in the game.** The bitrate adapts automatically when the network is busy, following loss, round-trip variation and decode headroom, while error correction scales to measured loss with supporting hosts. An interrupted stream recovers into the running game, holds through up to a minute of network silence, follows your phone across network changes on supporting hosts, and surfaces OEM-specific 60 Hz unlock hints in [Stream Doctor](docs/stream-health.md) when an Android 15 or 16 phone clamps high-refresh streams.
- **Real VRR,** on by default with Variable refresh rate: on a G-Sync, FreeSync, HDMI VRR or Android adaptive screen, frames land on the game's own rhythm instead of the network's. Fixed high-refresh screens can hold an even cadence with Fractional V-Sync. [How it works](docs/real-vrr.md)
- **Frame Warp 2,** with a supporting PC (Rubylight 6.5 and later; 3D projection in 7.0.1): projects mouse, right-stick and gyro camera turns through a full 3D rotational homography with scanout-lead prediction, joint stick+gyro learning, central crosshair lock so your reticle stays pinned, and HDR-safe edge fades. [How it works](docs/protocol/frame-warp.md)

**Measured on real hardware** ([measurements](docs/measurements.md) · [Rust engine record](docs/PARITY-MATRIX.md#october-23-rust-engine-against-the-c-engine-on-android-b8)):

- **6.92 ms median end-to-end picture age** (0.92 ms decode, 0.12 ms assembly) at HEVC 1080p60 40 Mbps over 5 GHz Wi-Fi on Android, **0 dropped frames** at 1% and 5% injected packet loss, and a flat 154 MB memory footprint across a 30-minute soak.
- **Real VRR** cuts off-rhythm frames (>1 ms off game timing) from **10.2–19.4% to 2.5–3.1%** on a clean local link (1080p120 uneven cadence across PyroWave, HEVC and AV1, adding 1.3–1.5 ms median) and cuts Windows 240 Hz VRR tearing on uneven cadence from **34.3% to 0.2%** (120 fps **1.9% to 0.0%**, HEVC over Wi-Fi).
- **Balanced phase-lock** on 120 Hz Android cuts off-cadence display intervals from **7.73% to 0.10%** at 120 fps; the **zero-dot TV keepalive** lifts Android TV rendered callbacks from **0% to 97.7%** at 4K60.
- **PyroWave** GPU decode handles **4K120 at 1.4 Gbps in 2.6–2.7 ms** (0 dropped frames), and **beam racing** puts the middle row on screen **1.4 ms sooner** at 1080p60 on a 240 Hz VRR display (5.32 to 3.93 ms median mid-row age).

### The picture and sound your setup can play

H.264, HEVC and AV1 run on the hardware decoder, alongside GPU-accelerated PyroWave on Windows, Linux, Android and Apple silicon Macs (through native Metal). Linux decodes through VA-API, Vulkan Video, V4L2 M2M (including Steam Deck and ARM handhelds) or NVDEC, and can render straight to DRM/KMS without a desktop session. On arm64 Android devices, custom Vulkan GPU driver ZIPs work on both **Snapdragon Adreno** and **ARM Mali / MediaTek** (PanVK/Mesa) for PyroWave and the Vulkan video renderer (H.264, HEVC and AV1) with automatic system-driver fallback. HDR10 works with any HDR-capable host; HDR10+, HLG and Dolby Vision light up where the PC, decoder and display support them, and sharper colored text (4:4:4) checks hardware support up front before starting. Upscaling uses AMD FSR 1 or Snapdragon GSR on Android, MetalFX on macOS, or GPU video enhancement on Windows.

Sound comes in stereo, 5.1, 7.1 and 7.1.4, or as PCM, Dolby Digital or Dolby Digital Plus passed through to a receiver, soundbar or TV. With a supporting host (Rubylight 7.0 and later), **Couch Party Audio** lets every player balance game and voice volume, set voice ducking (Off, Subtle -6 dB, Clear -12 dB), adjust per-guest volume, mute and stereo pan, and lets the session owner mirror game sound to the PC's speakers while default solo streams bypass the mixer with zero added delay. **Play audio on the PC too** can also be overridden per game, per profile or per PC on both Android and desktop so specific apps or desktop streams keep PC speakers or AV receivers active. The microphone has echo cancellation on every platform, plus noise suppression, gain and one-tap mute on Android.

### Every controller, touch and pen

Up to 16 controllers, with mapping per model, **Stick outer dead zone (0–50%)**, **Trigger dead zone** and live visual response curves in Controller Studio. Sunshine-based PCs add DualSense adaptive triggers, motion and touchpads; on Android, Nightjar's built-in drivers cover DualSense (with lightbar and waveform haptics), Xbox, Switch Pro and direct HID / Bluetooth LE for the physical **Steam Controller (2026)** over USB, Bluetooth LE and its wireless puck (also supported natively on desktop: dual capacitive trackpads, grip and stick touch, gyro, haptics, settings and firmware attributes, yielding cleanly when forwarded over USB). On Windows and Linux a DualSense plays its speaker and haptics over Bluetooth too.

A **zero-latency client-side cursor (`0x5542`)** draws the host's own cursor locally at your display's refresh rate on Android (Local cursor) and desktop Nightjar, including a synced host cursor sprite overlay in desktop **Captured** mouse mode so pointers never lag behind a video round trip. Touch works as a trackpad, directly, as multi-touch or with a local cursor, with pinch zoom; pens send pressure and tilt; and laptop touchpads send native touchpad gestures to PCs that take them.

- **Sculpted on-screen controller & mobile FPS touch zones.** A dark-metal on-screen controller with double-ring analog sockets, ruby press glow and an in-stream layout editor (grid snapping, Undo, mirror lock, per-control Touch area, Xbox/PlayStation/Nintendo glyphs, per-orientation and per-controller layouts, and a pointer touchpad). Add **mobile FPS touch zones** (floating WASD with push-to-sprint, floating analog sticks, stealth camera look with tap clicks) and **custom keyboard/mouse buttons** (keys, chords, mouse clicks and scroll wheel with Hold, Toggle and Aim-while-holding modes), or start from built-in FPS (Keyboard & mouse), FPS (Gamepad) and quick split-screen presets. Controls auto-hide when a physical controller connects and can also act as their own player.
- **A real PC keyboard.** Esc, F1 to F12, arrows and sticky modifiers, by touch, controller or TV remote, and a soft keyboard that opens when a text field on the PC takes focus.
- **Your own hotkeys.** Every stream hotkey can be changed or turned off, your keyboard shortcuts become Control Center cards, and controller chords open the Control Center.
- **Input-only.** An **Input-only** stream sends controls and feedback without the video, to any PC.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/stream-controls.webp" alt="A stream with the Modern on-screen controls: two sticks, a D-pad, A B X Y, shoulder buttons and triggers over the game (demo stream)"><br><sub><b>On-screen controls.</b> Sticks, D-pad, buttons and triggers where you put them.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/stream-keyboard.webp" alt="A stream with Nightjar's PC keyboard open: Esc, F1 to F12, arrows, navigation keys and modifiers, with G focused for a controller (demo stream)"><br><sub><b>The PC keyboard.</b> Every key of a desktop keyboard, by touch or controller.</sub></td>
</tr>
</table>

### Tune it while you play

The **[Control Center](docs/controls.md#the-control-center)** opens over the stream as a focused 4-tab drawer (**Quick**, **Picture**, **Audio**, **Controls & PC**) with a live telemetry header, live bitrate controls and LB/RB or trigger tab switching. It docks at the side, or rises as a sheet on a phone held upright, with Return to stream, Disconnect and Quit game always anchored below. It changes bitrate and frame rate during a stream on hosts that accept it, and lets you switch captured monitors live (`Ctrl+Alt+Shift+F1`–`F12`) without disconnecting. With a supporting host there is much more: **Couch Party Audio**, **one-tap host updates**, the PC's Radeon or NVIDIA graphics settings, per-game frame generation on the PC, **Suspend game** to pause the game on the PC, **Save clip** for the last moments of the stream, **Continue here** to move a running game to the device in your hands, **Stream here too**, a second screen for dual-screen devices, **Microphone only**, and the PC's power controls.

With Apollo, Vibepollo and Rubylight, clipboard text travels to the PC. With a supporting PC, the clipboard syncs both ways with images, and files, shared folders and USB devices plugged into your device reach the PC. On Windows, devices already shared in `usbipd-win` offer an **Automatic** toggle and forward at stream start or plug-in with no administrator prompt (even while another driver holds them); on Linux, automatic USB forwarding uses non-interactive polkit rules without a password prompt.

A performance overlay in three levels of detail shows the network and decoding, and the PC's CPU, GPU and video encoder readings from a host that sends them. The [Stream Doctor](docs/stream-health.md) names what made the stream stutter with the number behind it and offers fixes for this stream that one tap undoes, and an input latency test, a decoder benchmark that runs without a PC, frame timings as CSV, a network speed test and redacted problem reports help find the rest.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/readme/control-center.webp" alt="Nightjar's Control Center over a running game showing Quick cards for keyboard, PC keyboard, overlay and touch mode, plus Return to stream, Disconnect and Quit game (demo stream)"><br><sub><b>The Control Center.</b> Everyday stream controls, live bitrate, picture, audio and PC options in a focused 4-tab drawer, with Disconnect and Quit game always in reach.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/readme/stream-stats.webp" alt="A stream with the Statistics overlay: resolution, codec, frame rate, bitrate, round trip, decode time and the PC's CPU and GPU readings (demo stream with scripted readings)"><br><sub><b>Know why a stream stuttered.</b> The overlay, from one line to every stage.</sub></td>
</tr>
</table>

### Play together, and away from home

- **Join as a guest.** On a PC that offers guests, **Join** on a game another device plays asks that device to let you in: the same picture and sound, your own controller, and the keyboard and mouse only if the player grants them.
- **Invite a friend over the internet.** **Guests** in the Control Center makes a one-time link, `rubylight://invite`, for one friend. Their Nightjar opens it, or takes it pasted under **Add PC**, and joins as a guest without a PIN or port forwarding once you let them in.
- **Take a co-op seat.** Take a free player slot in a PC's split-screen co-op session, or return to your own.
- **Play away from home.** **Play away from home** in a PC's settings walks you through connecting this device and the PC over a private VPN such as Tailscale, then tests the PC from where you are. Nightjar also tries the PC's IPv6 address and a forwarded port, and with a supporting PC, a direct path both sides punch through their routers, without port forwarding. [Play away from home](docs/remote-setup.md)
- **Wake it from away.** With a supporting PC, both Android and desktop Nightjar can wake a sleeping PC from outside your home network through an enrolled LAN wake relay, with live status, Cancel and Retry. Any always-on computer at home can serve as that relay using desktop Nightjar's **Act as a LAN wake relay** toggle under **Settings → Streaming** or the headless `nightjar wake-relay` CLI. [Wake the PC from away](docs/remote-setup.md#wake-the-pc-from-away)

### Private by design

No accounts, advertising or analytics, and nothing sent to its developers. Video, audio, input, clipboard and files travel only between your device and your PC. Licensed under the GPL-3.0 and developed in the open.

<sub>The pictures and the film on this page use Nightjar's offline demo with a sample library and an original test animation; the readings shown in them are scripted, not measured.</sub>

The [feature overview](docs/features.md) lists everything, with a link to each guide, and [each release](https://github.com/RamazanKara/nightjar/releases) says what changed.

## What players are saying

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top"><p><em>“The inclusion of support for high polling mice and keyboard, the smoothness of the VRR, the reduced latency overall; I'm absolutely floored by how good it's turned out!”</em></p><p><sub><strong>— /u/flyingk</strong></sub></p></td>
    <td width="50%" align="center" valign="top"><p><em>“Nightjar is currently my favourite Android client. I really love its modern, clean UI. It feels great to use!”</em></p><p><sub><strong>— daniel7277</strong></sub></p></td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top"><p><em>“The integrated library, session controls, and host-aware options make it feel like a complete console experience.”</em></p><p><sub><strong>— tylerlane</strong></sub></p></td>
    <td width="50%" align="center" valign="top"><p><em>“thank you for creating such a beautiful, clean Android client.”</em></p><p><sub><strong>— rishisinghawadhiya</strong></sub></p></td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top"><p><em>“I really like your modern on-screen controller design.”</em></p><p><sub><strong>— magicwand9099</strong></sub></p></td>
    <td width="50%" align="center" valign="top"><p><em>“the vrr works wonders”</em></p><p><sub><strong>— u/Potential_Sorbet1809</strong></sub></p></td>
  </tr>
</table>

<details>
<summary><strong>More feedback from players</strong></summary>

- *“Played for about 30 minutes, worked great, no issues.”* — **elkinjosetm**
- *“I believe Nightjar is currently the superior client for Android.”* — **jun182**
- *“It looks absolutely beautiful”* — **daniel7277**
- *“feels absolutely amazing! It's so satisfying.”* — **daniel7277**
- *“I love nightjar”* — **ASE236-lang**
- *“the telemetry/export tools make this kind of investigation much easier.”* — **VirtualGIT20**
- *“its working perfectly right now.”* — **leonardo7999-byte**
- *“I have been using nightjar and reporting issues to the developer! It has been great!”* — **u/ssjucrono**
- *“much more plug and play and easier to understand.”* — **u/wolf0x**

</details>

## Install

Download from the [latest release](https://github.com/RamazanKara/nightjar/releases/latest). Every release publishes the SHA-256 of each file in `SHA256SUMS-<version>.txt`.

| Platform | Package | How to install |
| --- | --- | --- |
| Android phones, tablets and handhelds | [Google Play](https://play.google.com/store/apps/details?id=com.butterpollo.client) or [`nightjar.apk`](https://github.com/RamazanKara/nightjar/releases/latest/download/nightjar.apk) | Install from [Google Play](https://play.google.com/store/apps/details?id=com.butterpollo.client), or open the APK from GitHub Releases and allow installation. For APK updates through [Obtainium](https://github.com/ImranR98/Obtainium), add `https://github.com/RamazanKara/nightjar`. |
| Android TV and Fire TV | [Google Play](https://play.google.com/store/apps/details?id=com.butterpollo.client) or [`nightjar.apk`](https://github.com/RamazanKara/nightjar/releases/latest/download/nightjar.apk) | Install from [Google Play](https://play.google.com/store/apps/details?id=com.butterpollo.client) on Android TV, or install AFTVnews' [Downloader](https://www.aftvnews.com/downloader/) from the TV's app store, enter the code **`3815143`** and install the APK it downloads. The code always points to the latest release. |
| macOS 13 or later | `nightjar-desktop-<version>-macos-universal.dmg` (Apple Silicon & Intel) | Open the `.dmg`, drag `Nightjar.app` to Applications and [allow it to open](protocol/desktop/README.md#install) on first start. |
| iOS and iPadOS 16 or later | `Nightjar-<version>-ios-arm64.ipa` | Sideload the `.ipa` with AltStore, SideStore, Sideloadly or Xcode; see [Nightjar on iOS and iPadOS](docs/ios.md). |
| Windows 10 and 11 | `nightjar-desktop-<version>-windows-x86_64-setup.exe`, or `…-windows-arm64-setup.exe` on ARM64 PCs such as Snapdragon X laptops | Run the installer. It installs for the current user without administrator rights and updates in place, keeping settings and paired PCs. The `.zip` contains the same files and runs without installation. |
| Debian, Ubuntu | `nightjar-desktop-<version>-linux-x86_64.deb` | `sudo apt install ./nightjar-desktop-<version>-linux-x86_64.deb` |
| Fedora | `nightjar-desktop-<version>-linux-x86_64.rpm` | `sudo dnf install ./nightjar-desktop-<version>-linux-x86_64.rpm` |
| Other Linux distributions | `.AppImage` or `.tar.gz` | Make the AppImage executable and run it, or unpack the archive and run `./nightjar`. |
| Steam Deck and other Linux handhelds | `nightjar-desktop-<version>-x86_64.flatpak` | Install it with `flatpak install --user`; [Steam Deck](docs/steam-deck.md) covers Game Mode and HDR. |
| Linux on ARM handhelds and boards | The same packages and the Flatpak, with `aarch64` in the name | As above. |

Release APKs are signed with the Nightjar release key (certificate SHA-256 `312ed322c7c29d1aec4fae4a3979ebcb557af44d821d7f4746c0968548eb630b`), so every later release installs over the previous one. Outside Google Play, the Android app checks GitHub for new releases and asks before installing one. The Windows installer and the AppImage check once per launch and update with one click, keeping settings and paired PCs; a portable Windows copy links to the release page.

Nightjar has its own application ID and pairs separately, so it installs beside other Moonlight clients without affecting them. [Installing the desktop client](protocol/desktop/README.md#installing) covers removal, signing and the location of settings.

## Get started in three steps

1. **Set up the PC.** Install a Moonlight-compatible host on it, such as [Sunshine](https://github.com/LizardByte/Sunshine), [Apollo](https://github.com/ClassicOldSong/Apollo), [Vibepollo](https://github.com/Nonary/Vibepollo) or [Rubylight](https://github.com/RamazanKara/Rubylight).
2. **Pair.** Open Nightjar on the same network. It lists the PCs it finds; otherwise choose **Add PC** and enter the PC's address. Select the PC and enter the PIN that Nightjar shows in the host's web UI, or with a Rubylight PC choose **Scan QR code** and scan the code its console shows. If the host grants permissions per device, allow this device to list, view and launch apps, and the input types you use.
3. **Play.** Pick a game.

The [quick start](docs/quick-start.md) and [pairing guide](docs/pairing.md) cover each step, including one-time PINs and Wake-on-LAN. To play outside your home network, see [Play away from home](docs/remote-setup.md).

## Host compatibility

Discovery, PIN pairing, Wake-on-LAN, the app library, H.264, HEVC and AV1, HDR10, surround sound, all input types, stream recovery and diagnostics work with every Moonlight-compatible host. Further features depend on what the host reports:

| Host capability | Provided by | What Nightjar adds |
| --- | --- | --- |
| Sunshine protocol extensions | Sunshine and hosts built on it | DualSense adaptive triggers and lightbar, controller motion and touchpads, native touch and pen |
| Device permissions and virtual displays | Apollo, Vibepollo, Rubylight | One-time PIN pairing, per-device permissions, a virtual display at the device's resolution, fractional refresh rates, clipboard transfer and server commands |
| Rubylight native API and stream extensions | [Rubylight](https://ramazankara.github.io/Rubylight/) 3.0 and later | Home with games from every store, the Session and graphics page with Radeon settings, QR pairing, clipboard sync, files, shared folders and USB forwarding, co-op sessions, HDR10+, HLG and Dolby Vision, 7.1.4 and audio passthrough, bitrate and frame-rate changes during a stream, host hardware readings |
| Rubylight 6.5 extensions | Rubylight 6.5 and later | Frame Warp 2, Quick Suspend, Instant Replay (Stream DVR), the launch curtain, the PC's side of the Stream Doctor, waking the PC from away through a wake relay, the PC's video encoder load |
| Rubylight 7.0 / 7.0.1 extensions | Rubylight 7.0 and later | Couch Party Audio (`0x554C`), Host Hub Sync (per-game profiles, ETag covers, override summaries), zero-latency cursor position sync (`0x5542`), Frame Warp 2 3D rotational projection and crosshair lock, per-game PC speaker routing (`play_audio_on_pc`), live monitor switching (`Ctrl+Alt+Shift+F1`–`F12`), one-tap host updates |

The **Error correction** setting and host-side automatic bitrate also work with Sunshine-based PCs that support them, PyroWave works with any host that offers it, and Dolby passthrough on Android also comes from other PCs that offer it. When a PC's host lacks a feature, Nightjar hides it or names the host setting or permission it requires. [Host feature support](docs/PARITY-MATRIX.md) lists every capability and the hosts known to provide it.

## Requirements

| Platform | Requirement |
| --- | --- |
| Android, Android TV, Fire TV | Android 7.1 or newer. PyroWave needs 64-bit Android 10 or newer with Vulkan 1.1. Audio passthrough needs Android 10 or newer; 7.1.4 needs Android 12L or newer and a 12-channel output. |
| macOS | macOS 13 or later, on Apple Silicon or Intel. PyroWave defaults to CPU decoding. On Apple silicon, choose **GPU** in Settings to use native Metal ([PyroWave decode](docs/pyrowave-decode.md)). |
| iOS, iPadOS | iOS or iPadOS 16 or later, on iPhone or iPad (arm64). |
| Windows | Windows 10 or 11, x86-64 or ARM64 (a native build for each). HDR needs an HDR display with HDR turned on in Windows. PyroWave GPU decoding needs Vulkan 1.3. |
| Linux | x86-64 with glibc 2.35 or newer: Ubuntu 22.04, Debian 12, Fedora 36 or later; aarch64 packages for ARM handhelds and boards. Hardware decoding through VA-API (including the native VA-API decoder for 8-bit H.264/HEVC), Vulkan video, V4L2 M2M or NVDEC. |
| PC | A Moonlight-compatible host. The host's own requirements apply. |

Use the built-in decoder benchmark to measure your own device; community-submitted results live in [device results](docs/devices.md#devices).

## Documentation

The [documentation index](docs/index.md) lists every page. The most used:

| Topic | Pages |
| --- | --- |
| Setup | [Quick start](docs/quick-start.md), [pairing and permissions](docs/pairing.md), [play away from home](docs/remote-setup.md) |
| Daily use | [Home and the session menu](docs/console.md), [the Control Center](docs/controls.md#the-control-center), [controls](docs/controls.md), [clipboard, files and USB devices](docs/sharing.md) |
| Tuning | [Video and latency](docs/video-and-latency.md), [recovery and automatic quality](docs/recovery-and-quality.md), [settings reference](docs/settings.md) |
| Problems | [Troubleshooting](docs/TROUBLESHOOTING.md), [stream health](docs/stream-health.md), [FAQ](docs/faq.md) |
| Desktop | [Nightjar for macOS, Windows and Linux](protocol/desktop/README.md), [Android and desktop compared](docs/CLIENT-PARITY.md) |

## Building from source

The [macOS guide](protocol/desktop/README.md#macos) covers installing the release download, running the Rust client and packaging Nightjar.app yourself.

The Android app builds with Gradle and JDK 21; its native code needs the Android NDK and Rust. The streaming engine and the desktop client are a Cargo workspace under [`protocol/`](protocol), shared by both apps.

- [Building Nightjar](docs/building.md): toolchains, tests, signing, the release workflow and the documentation checks.
- [Building the desktop client](protocol/desktop/README.md#building): Windows and Linux builds and packaging.

## Contributing

Report bugs and request features in the [issue tracker](https://github.com/RamazanKara/nightjar/issues/new/choose). [Device results](docs/devices.md) explains how to submit your device's benchmark, and [translations](docs/TRANSLATIONS.md#help-translate) explains how to correct or add a language. Nightjar ships in 15 languages on Android, Windows, Linux and macOS.

## Privacy

Video, audio, input, clipboard contents and files travel only between your device and your PC. Nightjar contacts GitHub to check for updates (the Google Play build updates through Play instead) and Moonlight's STUN server (`stun.moonlight-stream.org`) to learn the network's public address, so it can tell whether the PC is reachable from outside. On Android it also uses Moonlight's connection-test server (`android.conntest.moonlight-stream.org`) to diagnose connection failures. Problem reports stay on the device until you share them. The [privacy policy](docs/PRIVACY.md) has the details.

## License and credits

Nightjar is licensed under the [GNU General Public License v3.0](LICENSE.txt). Everyone who helped, with their GitHub names, is in [CONTRIBUTORS.md](CONTRIBUTORS.md).

**Pull request contributors** — thank you to everyone whose pull requests have been merged into Nightjar:
- **Wan Arif** ([@zerofltexx](https://github.com/zerofltexx)) for Apple TV (tvOS) support ([Rubylight#284](https://github.com/RamazanKara/Rubylight/pull/284)), **Cliwen21** ([@cliwen21](https://github.com/cliwen21)) for iPhone Duo screens and fold-aware layouts ([Rubylight#295](https://github.com/RamazanKara/Rubylight/pull/295)), **Karan Misra** ([@kidoman](https://github.com/kidoman)) for Apple CI runner retries and release verification ([Rubylight#300](https://github.com/RamazanKara/Rubylight/pull/300)), and **harleybong** ([@harleybong](https://github.com/harleybong)) for webOS packaging, quit handling, build optimization, defaults, polling, and cover-blur memory improvements ([#388](https://github.com/RamazanKara/nightjar/pull/388)–[#393](https://github.com/RamazanKara/nightjar/pull/393)).
- Also thank you to [@umbertomarotta](https://github.com/umbertomarotta), [@chakib-belgaid](https://github.com/chakib-belgaid), [@griff12](https://github.com/griff12), [@justin-delano](https://github.com/justin-delano), [@madesho](https://github.com/madesho), [@kobimx](https://github.com/kobimx), [@fpanizza1](https://github.com/fpanizza1), [@MarcAlmirallBertran](https://github.com/MarcAlmirallBertran), and [@Sapd](https://github.com/Sapd) for their merged pull requests.

Nightjar is a fork of [Moonlight Android](https://github.com/moonlight-stream/moonlight-android) by Cameron Gutman, Diego Waxemberg, Aaron Neyer, Andrew Hennessy and contributors, and was previously published as Butterpollo and as Rubylight Android ([rename history](docs/RENAME.md)). It incorporates work from these GPL-3.0 projects:

- [moonlight-common-c](https://github.com/moonlight-stream/moonlight-common-c), the protocol library Nightjar's Rust engine was ported from and the project Nightjar began as, and [moonlight-qt](https://github.com/moonlight-stream/moonlight-qt) by Cameron Gutman and contributors, for the desktop client's keyboard and controller tables, decoder setup, default bitrate curve, drawing straight to the display through DRM/KMS on Linux and the display's native resolution on macOS, and Moonlight's FFmpeg patch for HEVC 4:4:4 hardware decoding on Windows ([moonlight-qt-deps](https://github.com/moonlight-stream/moonlight-qt-deps))
- [Artemis Android](https://github.com/ClassicOldSong/moonlight-android) by ClassicOldSong, for Apollo extension behavior, decoder setup and the touchpad gestures (tap to click, two-finger scroll, tap-and-drag), which Umberto Marotta ported
- [Moonlight V+](https://github.com/qiin2333/moonlight-vplus) by qiin2333, for soft-keyboard, stylus handwriting isolation, Android 16.1+ keyboard capture, Nintendo Joy-Con L+R pairing, encrypted backup/SAF sync workflow, home-screen widget and embedded host WebUI concepts, decoder and controller handling, the GL renderer probe, inspiration for the Hold-Start radial quick wheel, draggable 4-style performance HUD and analog stick calibration wizard, the passive USB waveform haptics companion architecture for Razer Kishi Sensa HD and waveform-to-rumble fallback (`binding/input/haptics/`), audio-to-haptics UX inspiration, and in-stream microphone input switcher inspiration (#727), alongside [Moonlight V+ PC](https://github.com/qiin2333/moonlight-qt), for controller button hints, the desktop client's D3D11 draw pass, AI enhancement, touchpad input, Linux USB forwarding, crash dumps, update check, macOS DualSense Bluetooth HID research and the Universal macOS `.dmg` packaging flow
- [AlkaidLab/moonlight-audio-haptics](https://github.com/AlkaidLab/moonlight-audio-haptics) (Apache-2.0), as architectural inspiration for Nightjar Android's client-side audio-to-haptics scene modes and output-target routing (implemented independently in Rust/Java), and [PeaSyo](https://github.com/Geocld/PeaSyo) (AGPL-3.0), for documenting the Razer Kishi HID-PCM wire-format facts used by `KishiPcmEncoder.java` and `KishiUsbHapticsSink.java`
- [Moonlight X](https://github.com/MoreOrLessSoftware/moonlight-android/tree/mlsoft-x) by MoreOrLessSoftware, for Exynos and Tensor decoder settings and the Vulkan renderer
- [Moonlight iOS/tvOS](https://github.com/moonlight-stream/moonlight-ios) by Cameron Gutman and contributors (GPL-3.0), for the Apple TV controller selection rule
- [jvanderv42's Nightjar fork](https://github.com/jvanderv42/nightjar), for the per-controller gyroscope mapping (axes, inversion, sensitivity and the Flydigi preset) and the in-stream motion readings
- [moonlight-noir](https://github.com/derflacco/moonlight-android) by derflacco, for decoder low-latency settings and the Android CPU warm-up profiles
- Nonary's moonlight-qt fork, the reference for the desktop client's VRR pacing and D3D11VA rendering, and the source of the Windows VRR sync switch `blank` (`stream/present/{pacer,vrr}.rs` and `stream/render/pacing.rs`), the macOS refresh range (`client/protocol/desktop-media/src/mac_display.rs`, commit 19758e5e6), and SteamOS/Flatpak Gamescope WSI host-layer preference, Steam Input controller identity, Steam Performance Overlay VRR advisory detection, and opt-in BenQ GR10 dock VRR recovery (`packaging/linux/flatpak/`, `stream/steamos_vrr/`)
- [Punktfunk](https://git.unom.io/unom/punktfunk) (MIT / Apache-2.0), as an architectural reference for Nightjar's native SteamOS Decky Loader plugin (`client/decky/`)
- [Nonary/moonlight-common-c](https://github.com/Nonary/moonlight-common-c), for the DualSense waveform protocol and the controller speaker PCM format, and Nonary's moonlight-qt fork by Chase Payne at commit b72d0c2, for the DualSense speaker over Bluetooth (`client/protocol/desktop-media/src/dualsense_bt_audio.rs`), built on mrFunkill's [decky-dualsense-wired](https://github.com/mrFunkill/decky-dualsense-wired) research
- [jlobue10/moonlight-android](https://github.com/jlobue10/moonlight-android) and [jlobue10/moonlight-qt-arm](https://github.com/jlobue10/moonlight-qt-arm) by jlobue10, for Steam Controller (2026) Bluetooth LE GATT and HID-over-GATT support (`SteamControllerBleDriver.java`, `SteamControllerBleManager.java`, `sc26_hid.rs`, and `steam_controller_2026.rs`), alongside Linux `hid-steam`, SDL's `SDL_hidapi_steam_triton.c` (zlib), and `SteamController-Android` (MIT)

The desktop and iOS builds include [cros-codecs](https://github.com/chromeos/cros-codecs), [OpenH264](https://github.com/ralfbiedert/openh264-rust) and [rav1d](https://github.com/memorysafety/rav1d). Their [decoder notices](protocol/desktop/assets/NOTICE-DECODERS.txt) ship with each build, alongside the license for [libde265](https://github.com/strukturag/libde265).

The bundled third-party components (PyroWave, Granite, volk, KosmicKrisp from Mesa, the Khronos Vulkan loader, SPIRV-Tools, SPIRV-Headers, libadrenotools, AMD FSR 1, Qualcomm SGSR 1, SDL, FFmpeg, the Figtree font and others) keep their own licenses. [License and credits](docs/index.md#license-and-credits) names each contribution and the notices to retain when redistributing.

<sub>Thank you to everyone who opened pull requests, reported bugs, requested features and tested builds; you are all in [CONTRIBUTORS.md](CONTRIBUTORS.md).</sub>
