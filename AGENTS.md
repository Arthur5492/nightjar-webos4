# Nightjar

Host-neutral Moonlight-protocol client for Android and desktop. **`Rubylight/client/` is the sole editing source of truth for Nightjar** — never edit the mirrored `RamazanKara/nightjar` repository directly (`nightjar-mirror.yml` mirrors `client/` fast-forward once Nightjar checks pass).

- Start from the [code map](docs/code-map.md) and its narrowest test.
- Gate host extras by `HostCapabilities`, never by brand; user-facing text says Nightjar.
- Never add client-side workarounds in Nightjar to compensate for third-party host bugs (such as duplicate `<uniqueid>` on Vibepollo/Sunshine); fix host-side issues on the host when it is Rubylight, and otherwise tell the reporter it is a host-side bug.
- Android and desktop stay at parity: shared Rust lives under `protocol/`, and a decision both apps make goes in `nightjar-policy` (`protocol/policy/`), which Android reaches through JNI; touch controls are Android-only.
- Desktop builds for Windows, Linux and macOS: gate Linux-only code with `target_os = "linux"` (`cfg(unix)` includes macOS); a changed shader `.spv` needs `protocol/desktop-media/src/metal/generate.py`.
- Settings are declared once in `protocol/policy/settings.toml`; `python3 scripts/generate-settings.py` writes the generated Rust, Java and `docs/settings.md`, which are never edited by hand (`--check` finds stale ones). Design tokens live in `design/tokens.json` and are checked with `python3 scripts/gen_design_tokens.py --check`.
- Fewer settings: a safe, measured default instead of a new setting; merge related ones, drop always-right switches, hide what doesn't apply. A removed, merged or renamed key migrates or clears its stored values, and a retired name is never reused (`SettingsKeysTest`). A setting's help says what the player gets, what it costs and when to change it, in two short sentences, in both apps and all translations.
- Never change applicationId `com.butterpollo.client` or the signing key.
- Tiered workflow (from the Rubylight repo root):
  - **Tier 0 (Linux / local fast loop):** `python3 tools/dev.py check --local` (or `tools\dev.ps1 check -Local` on Windows) and `python3 tools/dev.py cargo --client --incremental -- nextest run --profile local -p <crate> --locked` using the pinned `rust-toolchain.toml` (`1.98.1`, no `cargo +stable` overrides) and an NVMe-backed cache pool (`~/.cache/rubylight-target-pool` on Linux). Never set global `RUSTFLAGS` (it clobbers Android linker and ARM crypto flags). Single-ABI Android debug APKs use `-PabiFilters=arm64-v8a -PrustProfile=android-dev`; JVM unit tests support weight-balanced shards via `-PtestShard=1/2`.
  - **Tier 1 (Windows build worker) & Tier 2 (hardware devices):** Windows desktop builds/checks run on a Windows worker; Android/desktop device validation runs against an isolated candidate host (exit code 3 from host e2e/checks = AMD encoder hang, stop immediately).
  - **Tier 3 (CI & release):** prepare versions/notes idempotently with `python3 tools/release_prep.py <version>` (bumps `client/app/build.gradle`, assembles 3-tier release notes + `<=500`-char Play changelog via `tools/nightjar_notes.py`, audits contributor credits above the fold and zero port-credit leaks). Releases run a single trusted `release.yml` `dry_run=true` build on `main` (emitting `provenance.json`, scanned by Windows Defender) and promote those exact-SHA verified artifacts on stable tag push — never skip `dry_run`, never promote RC tags, and never tag without explicit approval.

## Release signing

`keystore.properties` lives outside the repository: copy it to `client/` for a release build and delete it after; never print or commit it. `apksigner verify --print-certs` must show SHA-256 `312ed322c7c29d1aec4fae4a3979ebcb557af44d821d7f4746c0968548eb630b`.
