#!/usr/bin/env python3
"""Build a relocatable, ad-hoc-signed Nightjar.app (and optional sideloadable .ipa) for iOS / iPadOS."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

DESKTOP = Path(__file__).resolve().parent
WORKSPACE = DESKTOP.parent
DESKTOP_MEDIA = WORKSPACE / "desktop-media"
ROOT = WORKSPACE.parent

BUNDLE_ID = "io.github.ramazankara.nightjar.ios"
DEFAULT_DEPLOY_TARGET = "16.0"
IOS_PREFIX_TAG = "NIGHTJAR_IOS_PREFIX="


def parse_version_tuple(version):
    """Normalizes a dotted numeric version string into a 3-element `(major, minor, patch)` tuple."""
    raw = str(version).strip()
    if not re.fullmatch(r"\d+(?:\.\d+){0,2}", raw):
        raise ValueError(f"Invalid version string: {version!r}")
    parts = [int(n) for n in raw.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def parse_ios_prefix(log_text):
    """Extracts the native iOS dependency prefix from the tagged `NIGHTJAR_IOS_PREFIX=` line."""
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith(IOS_PREFIX_TAG):
            value = stripped[len(IOS_PREFIX_TAG):].strip()
            if value:
                return Path(value)
    raise RuntimeError(f"ios-deps.sh output missing {IOS_PREFIX_TAG}<path> line")

RUST_TARGETS = {
    ("iphoneos", "arm64"): "aarch64-apple-ios",
    ("iphonesimulator", "arm64"): "aarch64-apple-ios-sim",
    ("iphonesimulator", "x86_64"): "x86_64-apple-ios",
}

# Minimal full-screen LaunchScreen storyboard in Obsidian Ruby (#14161F) so iOS launches at native
# display resolution across every iPhone and iPad instead of 3.5" compatibility letterboxing.
LAUNCH_SCREEN_STORYBOARD = """<?xml version="1.0" encoding="UTF-8"?>
<document type="com.apple.InterfaceBuilder3.CocoaTouch.Storyboard.XIB" version="3.0" toolsVersion="22505" targetRuntime="iOS.CocoaTouch" propertyAccessControl="none" useAutolayout="YES" launchScreen="YES" useTraitCollections="YES" useSafeAreas="YES" colorMatched="YES" initialViewController="01J-lp-oVM">
    <device id="retina6_12" orientation="portrait" appearance="dark"/>
    <dependencies>
        <deployment identifier="iOS"/>
        <plugIn identifier="com.apple.InterfaceBuilder.IBCocoaTouchPlugin" version="22504"/>
        <capability name="Safe area layout guides" minToolsVersion="9.0"/>
        <capability name="documents saved in the Xcode 8 format" minToolsVersion="8.0"/>
    </dependencies>
    <scenes>
        <scene sceneID="EHf-IW-A2E">
            <objects>
                <viewController id="01J-lp-oVM" sceneMemberID="viewController">
                    <view key="view" contentMode="scaleToFill" id="Ze5-6b-2t3">
                        <rect key="frame" x="0.0" y="0.0" width="393" height="852"/>
                        <autoresizingMask key="autoresizingMask" widthSizable="YES" heightSizable="YES"/>
                        <viewLayoutGuide key="safeArea" id="6Tk-OE-BBY"/>
                        <color key="backgroundColor" red="0.07843137255" green="0.0862745098" blue="0.1215686275" alpha="1" colorSpace="custom" customColorSpace="sRGB"/>
                    </view>
                </viewController>
                <placeholder placeholderIdentifier="IBFirstResponder" id="iYj-Kq-Ea1" userLabel="First Responder" sceneMemberID="firstResponder"/>
            </objects>
            <point key="canvasLocation" x="53" y="375"/>
        </scene>
    </scenes>
</document>
"""


def output(*args):
    return subprocess.check_output(args, text=True, cwd=WORKSPACE).strip()


def dependencies(binary):
    """Lists dynamic libraries loaded by `binary` via `otool -L`."""
    lines = output("otool", "-L", binary).splitlines()[1:]
    return [line.strip().rsplit(" (compatibility version ", 1)[0] for line in lines]


def build_platform_and_minos(binary):
    """Returns `(platform_name, minos_tuple)` parsed from `vtool -show-build`."""
    text = output("vtool", "-show-build", binary)
    plat_match = re.search(r"^\s*platform\s+(\S+)", text, re.MULTILINE)
    minos_match = re.search(r"^\s*minos\s+([0-9.]+)", text, re.MULTILINE)
    if not plat_match or not minos_match:
        raise RuntimeError(f"Could not parse vtool -show-build output for {binary}:\n{text}")
    plat = plat_match.group(1).upper()
    minos = parse_version_tuple(minos_match.group(1))
    return plat, minos


def app_icon_contents():
    """Single-size iOS 16+ AppIcon asset catalog (actool synthesizes all iPhone/iPad variants)."""
    return {
        "images": [
            {"filename": "1024.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"},
        ],
        "info": {"author": "xcode", "version": 1},
    }


def build_info_plist(
    version,
    deploy,
    *,
    simulator,
    extra_icon_plist=None,
    has_asset_catalog=True,
):
    """Constructs the iOS/iPadOS Info.plist dictionary."""
    short_version = version
    bundle_version = version.split("-")[0]
    info = {
        "CFBundleExecutable": "nightjar",
        "CFBundleName": "Nightjar",
        "CFBundleDisplayName": "Nightjar",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleShortVersionString": short_version,
        "CFBundleVersion": bundle_version,
        "CFBundleSupportedPlatforms": ["iPhoneSimulator" if simulator else "iPhoneOS"],
        "LSRequiresIPhoneOS": True,
        "MinimumOSVersion": deploy,
        "UIDeviceFamily": [1, 2],
        "UILaunchStoryboardName": "LaunchScreen",
        "UIStatusBarHidden": True,
        "UIViewControllerBasedStatusBarAppearance": False,
        "UIRequiresFullScreen": False,
        "UISupportedInterfaceOrientations": [
            "UIInterfaceOrientationPortrait",
            "UIInterfaceOrientationLandscapeLeft",
            "UIInterfaceOrientationLandscapeRight",
        ],
        "UISupportedInterfaceOrientations~ipad": [
            "UIInterfaceOrientationPortrait",
            "UIInterfaceOrientationPortraitUpsideDown",
            "UIInterfaceOrientationLandscapeLeft",
            "UIInterfaceOrientationLandscapeRight",
        ],
        # Unlock 120 Hz ProMotion CADisplayLink refresh rates on iPhone Pro models.
        "CADisableMinimumFrameDurationOnPhone": True,
        # Enable iPadOS trackpad/mouse pointer and indirect touch events.
        "UIApplicationSupportsIndirectInputEvents": True,
        # Advertise MFi / DualSense / Xbox / Switch Pro / Joy-Con controller support.
        "GCSupportedGameControllers": [
            {"ProfileName": "ExtendedGamepad"},
            {"ProfileName": "MicroGamepad"},
        ],
        "GCSupportsControllerUserInteraction": True,
        "NSLocalNetworkUsageDescription": (
            "Discover and stream from the gaming PCs you pair with Nightjar."
        ),
        "NSBonjourServices": ["_nvstream._tcp"],
        "NSMicrophoneUsageDescription": (
            "Send microphone audio to your paired PC when you enable microphone forwarding."
        ),
        "NSCameraUsageDescription": (
            "Scan QR pairing and guest invite codes from your Rubylight host."
        ),
        "UIFileSharingEnabled": True,
        "LSSupportsOpeningDocumentsInPlace": True,
        "CFBundleURLTypes": [
            {
                "CFBundleURLName": "Rubylight pairing",
                "CFBundleURLSchemes": ["rubylight"],
            }
        ],
    }
    if has_asset_catalog:
        info["CFBundleIconName"] = "AppIcon"
    if extra_icon_plist:
        info.update(extra_icon_plist)
    if not has_asset_catalog:
        info.pop("CFBundleIconName", None)
    return info


def compile_assets_and_storyboard(app, work, deploy, sdk):
    """Compiles AppIcon.appiconset into Assets.car and LaunchScreen.storyboard into storyboardc."""
    icons_dir = DESKTOP / "packaging/icons/ios"
    xcassets = work / "Assets.xcassets"
    iconset = xcassets / "AppIcon.appiconset"
    iconset.mkdir(parents=True)
    (xcassets / "Contents.json").write_text(
        json.dumps({"info": {"author": "xcode", "version": 1}}, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(icons_dir / "1024.png", iconset / "1024.png")
    (iconset / "Contents.json").write_text(
        json.dumps(app_icon_contents(), indent=2) + "\n",
        encoding="utf-8",
    )

    partial_plist = work / "actool-partial.plist"
    actool_cmd = [
        "xcrun",
        "actool",
        "--compile",
        str(app),
        "--platform",
        sdk,
        "--minimum-deployment-target",
        deploy,
        "--app-icon",
        "AppIcon",
        "--output-partial-info-plist",
        str(partial_plist),
        "--target-device",
        "iphone",
        "--target-device",
        "ipad",
        str(xcassets),
    ]
    res = subprocess.run(actool_cmd, capture_output=True, text=True)
    extra_plist = {}
    has_asset_catalog = False
    if res.returncode == 0 and partial_plist.is_file() and (app / "Assets.car").is_file():
        extra_plist = plistlib.loads(partial_plist.read_bytes())
        has_asset_catalog = True
    else:
        # Fallback if actool is unavailable (e.g. Command Line Tools without full Xcode): copy raw icons.
        sys.stderr.write(f"warning: actool failed ({res.returncode}): {res.stderr.strip()}\n")
        for size in (120, 152, 167, 180, 1024):
            shutil.copy2(icons_dir / f"{size}.png", app / f"AppIcon-{size}.png")
        extra_plist = {
            "CFBundleIcons": {
                "CFBundlePrimaryIcon": {
                    "CFBundleIconFiles": ["AppIcon-120", "AppIcon-180", "AppIcon-1024"],
                }
            },
            "CFBundleIcons~ipad": {
                "CFBundlePrimaryIcon": {
                    "CFBundleIconFiles": ["AppIcon-152", "AppIcon-167", "AppIcon-1024"],
                }
            },
        }

    storyboard = work / "LaunchScreen.storyboard"
    storyboard.write_text(LAUNCH_SCREEN_STORYBOARD, encoding="utf-8")
    storyboardc = app / "LaunchScreen.storyboardc"
    ibtool_cmd = [
        "xcrun",
        "ibtool",
        "--compile",
        str(storyboardc),
        "--minimum-deployment-target",
        deploy,
        "--target-device",
        "iphone",
        "--target-device",
        "ipad",
        str(storyboard),
    ]
    subprocess.run(ibtool_cmd, check=True)
    return extra_plist, has_asset_catalog


def copy_licenses(notices, prefix):
    """Copies GPL/third-party notices and FFmpeg patches into the bundle's Licenses/ directory."""
    notices.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "LICENSE.txt", notices / "Nightjar-GPL-3.0.txt")
    shutil.copy2(ROOT / "CONTRIBUTORS.md", notices)
    shutil.copy2(DESKTOP / "assets/Figtree-OFL.txt", notices)
    shutil.copy2(DESKTOP / "assets/NOTICE-SONORA.txt", notices)
    shutil.copy2(DESKTOP / "assets/NOTICE-DECODERS.txt", notices)
    shutil.copy2(ROOT / "app/src/main/assets/pyrowave_notices.txt", notices)
    for notice in ("NOTICE-FSR1.txt", "NOTICE-SGSR1.txt"):
        shutil.copy2(ROOT / "app/src/main/assets" / notice, notices)
    shutil.copytree(prefix / "licenses", notices, dirs_exist_ok=True)
    shutil.copy2(DESKTOP_MEDIA / "ios-deps.sh", notices / "media-sources.sh")


def ios_build_env(base, triple, deploy):
    env = dict(base, IPHONEOS_DEPLOYMENT_TARGET=deploy)
    if triple == "x86_64-apple-ios":
        # openh264-sys2 0.9.10 prefixes NASM symbols for macOS but misses Intel
        # iOS Simulator. Use its portable C++ fallback on this simulator only.
        env["OPENH264_NO_ASM"] = "1"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true", help="bundle a debug build")
    parser.add_argument(
        "--simulator",
        action="store_true",
        help="build for the iOS Simulator (iphonesimulator) instead of a physical device (iphoneos)",
    )
    parser.add_argument(
        "--arch",
        choices=("arm64", "x86_64"),
        default="arm64",
        help="target architecture (default: arm64; x86_64 is simulator-only)",
    )
    parser.add_argument(
        "--ipa",
        action="store_true",
        help="also write an ad-hoc-signed sideloadable .ipa (Payload/Nightjar.app)",
    )
    parser.add_argument(
        "--deploy-target",
        default=os.environ.get("IPHONEOS_DEPLOYMENT_TARGET", DEFAULT_DEPLOY_TARGET),
        help=f"minimum iOS version (default: {DEFAULT_DEPLOY_TARGET})",
    )
    args = parser.parse_args()

    if sys.platform != "darwin":
        parser.error("build the iOS app on macOS with Xcode installed")
    sdk = "iphonesimulator" if args.simulator else "iphoneos"
    if (sdk, args.arch) not in RUST_TARGETS:
        parser.error(f"unsupported SDK/architecture combination: {sdk} / {args.arch}")
    if args.simulator and args.ipa:
        parser.error("--ipa is only for physical device (iphoneos) builds, not --simulator")

    triple = RUST_TARGETS[(sdk, args.arch)]
    profile = "debug" if args.debug else "release"
    deploy = args.deploy_target
    target_root = Path(
        json.loads(output("cargo", "metadata", "--no-deps", "--format-version=1"))["target_directory"]
    )

    import fcntl

    target_root.mkdir(parents=True, exist_ok=True)
    lock = (target_root / ".ios-package.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)

    env = ios_build_env(os.environ, triple, deploy)
    log = target_root / f"ios-deps-{sdk}-{args.arch}.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            ["bash", str(DESKTOP_MEDIA / "ios-deps.sh"), str(target_root / "ios-native"), sdk, args.arch],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise SystemExit(f"{log}\n" + "\n".join(log.read_text(encoding="utf-8").splitlines()[-30:]))
    log_text = log.read_text(encoding="utf-8")
    for line in log_text.splitlines():
        if line.startswith("ios-deps: "):
            print(line)
    prefix = parse_ios_prefix(log_text)
    if not prefix.is_dir():
        raise RuntimeError(f"ios-deps.sh did not print a valid prefix directory: {prefix}")

    pkgconfig = str(prefix / "lib/pkgconfig")
    env.update(
        NIGHTJAR_IOS_DEPS_DIR=str(prefix),
        NIGHTJAR_FFMPEG_DIR=str(prefix),
        PKG_CONFIG_PATH=pkgconfig,
        PKG_CONFIG_LIBDIR=pkgconfig,
        PKG_CONFIG_ALLOW_CROSS="1",
    )

    # Remap host build paths out of panic locations and pass -ObjC so static Objective-C classes
    # and categories inside libSDL3.a and libnightjar_ios_bridges.a are never stripped by ld64.
    # Pass via `--config` (never `RUSTFLAGS` env) so `.cargo/config.toml` ARM crypto cfg flags stay active.
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    roots = [
        (ROOT, "/nightjar"),
        (cargo_home, "/cargo"),
        (Path(output("rustc", "--print", "sysroot")), "/rust"),
        (target_root, "/target"),
    ]
    flags = [f"--remap-path-prefix={source}={public}" for source, public in roots]
    flags += ["-C", "link-arg=-ObjC"]
    config = """target.'cfg(target_os = "ios")'.rustflags = """ + json.dumps(flags)

    command = [
        "cargo",
        "--config",
        config,
        "build",
        "--locked",
        "-p",
        "nightjar-desktop",
        "--target",
        triple,
        "--message-format=json-render-diagnostics",
    ]
    if not args.debug:
        command.append("--release")

    build = subprocess.run(command, env=env, cwd=WORKSPACE, check=True, stdout=subprocess.PIPE, text=True)
    messages = (json.loads(line) for line in build.stdout.splitlines() if line.startswith("{"))
    version = next(
        value
        for message in messages
        if message.get("reason") == "build-script-executed"
        for name, value in message.get("env", [])
        if name == "NIGHTJAR_VERSION"
    )

    target = target_root / triple / profile
    with tempfile.TemporaryDirectory(dir=target) as work_dir:
        work = Path(work_dir)
        app = work / "Nightjar.app"
        app.mkdir(parents=True)
        binary = app / "nightjar"
        shutil.copy2(target / "nightjar", binary)
        binary.chmod(0o755)
        (app / "PkgInfo").write_bytes(b"APPL????")

        slices = output("lipo", "-archs", binary).split()
        if slices != [args.arch]:
            raise RuntimeError(f"{binary.name} has architectures {slices}, expected {args.arch}")
        plat, minos = build_platform_and_minos(binary)
        expected_plat = "IOSSIMULATOR" if args.simulator else "IOS"
        if plat != expected_plat:
            raise RuntimeError(f"{binary.name} has Mach-O platform {plat}, expected {expected_plat}")
        requested_minos = parse_version_tuple(deploy)
        if minos > requested_minos:
            raise RuntimeError(f"{binary.name} requires iOS {minos}, newer than requested {deploy}")
        for dep in dependencies(binary):
            if not dep.startswith(("/usr/lib/", "/System/Library/")):
                raise RuntimeError(f"{binary.name} dynamically links non-system library: {dep}")

        extra_icon_plist, has_asset_catalog = compile_assets_and_storyboard(app, work, deploy, sdk)
        copy_licenses(app / "Licenses", prefix)

        info = build_info_plist(
            version,
            deploy,
            simulator=args.simulator,
            extra_icon_plist=extra_icon_plist,
            has_asset_catalog=has_asset_catalog,
        )
        with (app / "Info.plist").open("wb") as plist_file:
            plistlib.dump(info, plist_file, fmt=plistlib.FMT_BINARY)

        # Ad-hoc sign Nightjar.app (required for Apple Silicon Simulator; sideloaders re-sign .ipa).
        subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)

        ipa_path = work / f"Nightjar-{version}-ios-{args.arch}.ipa"
        if args.ipa:
            payload = work / "Payload"
            payload.mkdir()
            subprocess.run(["ditto", str(app), str(payload / "Nightjar.app")], check=True)
            subprocess.run(
                ["ditto", "-c", "-k", "--norsrc", "--keepParent", str(payload), str(ipa_path)],
                check=True,
            )

        final = target / app.name
        previous = work / "previous.app"
        if final.exists():
            final.rename(previous)
        try:
            os.rename(app, final)
        except OSError:
            if previous.exists():
                previous.rename(final)
            raise
        print(final)
        if args.ipa:
            final_ipa = target / ipa_path.name
            ipa_path.replace(final_ipa)
            print(final_ipa)


if __name__ == "__main__":
    main()
