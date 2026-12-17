# Nightjar on the LG 50UM7360PSA

Setup notes and tools for one TV: LG 50UM7360PSA (2019), webOS 4.10, K5LP chip (Realtek), **rooted**, with SSH. The app's code is `main`'s plus one addition, pairing Bluetooth controllers from Settings; the rest of this branch is this folder. How the video path works is in [The webOS 4 media path](../../docs/webos4.md).

| File | Use |
| --- | --- |
| [install.sh](install.sh) | Installs an `.ipk` over SSH |
| [btpad.py](btpad.py) | Pairs Bluetooth gamepads over SSH, and shows what a gamepad sends |

In the commands below, `root@tv` stands for your TV's SSH address.

## Set it up

### 1. Build

This TV has no `libopus`, so the package must carry one. The `libopus.so.0` that moonlight-tv's package brings works.

```bash
NIGHTJAR_WEBOS_OPUS=/path/to/libopus.so.0 protocol/build-webos.sh
```

### 2. Install

```bash
tv/lg-50um7360psa/install.sh root@tv
```

It replaces the official Nightjar, which has the same app id. Its pairing and settings stay, in `/media/developer/temp/nightjar/`.

### 3. Let the app reach the video decoder

The decoder maps memory through `/dev/rtkmem`, which webOS leaves out of the app's sandbox. Without it, a stream is refused with "webOS keeps this app from the video decoder". Start Nightjar once, so that its sandbox exists, then on the TV as root:

```sh
jail=/var/palm/jail/com.butterpollo.nightjar
ls -ln /dev/rtkmem                      # must show 1, 14
mknod "$jail/dev/rtkmem" c 1 14
chown 0:5000 "$jail/dev/rtkmem"
chmod 660 "$jail/dev/rtkmem"
```

This gives Nightjar, and no other app, direct access to the chip's video memory.

- **Keeps working after:** restarting the app and installing a new version over it.
- **Run it again after:** uninstalling the app. Not tested: restarting the TV. If streams are refused after a restart, check this first.
- **Undo:** `rm /var/palm/jail/com.butterpollo.nightjar/dev/rtkmem`

### 4. Pair a Bluetooth gamepad (optional)

webOS has no screen for this, so Nightjar has one: **Settings → Controller**, then the button at the right of the title. Put the gamepad in pairing mode, choose **Search**, then **Pair**. With nothing paired yet, the button starts the search itself.

To pair it again after using it with another device, choose **Forget** first.

Tested with an 8BitDo Ultimate. It reconnects by itself when it is switched on again, and Nightjar picks it up even during a stream.

The same over SSH, for a gamepad that the page does not list or that sends nothing:

```bash
scp tv/lg-50um7360psa/btpad.py root@tv:/media/developer/btpad.py
```

Put the pad in pairing mode, then on the TV:

```sh
python /media/developer/btpad.py scan             # shows each device's address
python /media/developer/btpad.py pair <address>
python /media/developer/btpad.py test             # press buttons; Ctrl+C stops
```

## Stream settings

| Use | Codec | Picture | Bitrate |
| --- | --- | --- | --- |
| Best picture | HEVC | 4K60 with HDR10 | up to 50 Mbps |
| Alternative | H.264 | 1080p60 | up to 50 Mbps |

- **Do not use H.264 at 4K60:** the decoder takes 4K H.264 up to 30 fps only, and shows a black screen above that.
- **50 Mbps** is the limit in the TV's own table, for every codec.

## Measured on this TV

| | Result |
| --- | --- |
| HEVC 4K60 HDR10, 65 minutes | 29 ms average from a frame fed to its picture decoded (about 60 ms before the fix); 231,984 frames, none refused |
| H.264 1080p60, 69 minutes | 247,159 frames, none refused; this path reports no delay |
| HEVC 4K 10-bit at 50 Mbps, decoder alone | up to 87 fps |

## When something is wrong

- **The stream is refused:** step 3.
- **Frames skip when the game drops below 60 fps:** the panel follows the decoder's idea of the frame rate ([known limits](../../docs/webos4.md#known-limits)). Lower the game's settings until it holds 60.
- **The picture breaks up in HEVC:** see the trade-off in [Decoder delay on Realtek chips](../../docs/webos4.md#decoder-delay-on-realtek-chips).
- **Anything else:** `/media/developer/temp/nightjar/nightjar.log`. The decoder's lines start with `starfish:`.
