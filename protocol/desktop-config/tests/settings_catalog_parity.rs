//! Snapshot parity tests between generated desktop `Settings::default()` and `settings.toml`.

use std::collections::BTreeSet;

use nightjar_desktop_config::config::{
    DESKTOP_OVERRIDE_KEYS, DESKTOP_SETTING_KEYS, Settings,
};
use nightjar_policy::settings_catalog_gen as cat;

#[test]
fn desktop_default_serializes_every_catalog_field_except_skipped_and_retired() {
    let value = serde_json::to_value(Settings::default()).expect("Settings::default serializes");
    let serialized: BTreeSet<&str> = value
        .as_object()
        .expect("Settings serializes to JSON object")
        .keys()
        .map(String::as_str)
        .collect();

    // `packet_size` is #[serde(skip)].
    let skipped = BTreeSet::from(["packet_size"]);
    let expected: BTreeSet<&str> = DESKTOP_SETTING_KEYS
        .iter()
        .copied()
        .filter(|k| !skipped.contains(k))
        .collect();

    assert_eq!(serialized, expected);
    assert_eq!(DESKTOP_SETTING_KEYS.len(), cat::DESKTOP_SETTING_COUNT);
    assert!(!DESKTOP_OVERRIDE_KEYS.is_empty());
    for key in DESKTOP_OVERRIDE_KEYS {
        assert!(expected.contains(key), "override key {key} missing from serialized Settings");
    }
}

#[test]
fn desktop_default_round_trips_losslessly() {
    let defaults = Settings::default();
    let json = serde_json::to_string(&defaults).unwrap();
    let decoded: Settings = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, defaults);
}

#[test]
fn desktop_ux_control_settings_default_off_and_override_scopes_match() {
    let defaults = Settings::default();
    assert!(!defaults.minimize_to_tray);
    assert!(!defaults.pointer_region_lock);
    assert!(!defaults.disable_ui_gamepad);
    assert!(!defaults.floating_stream_button);
    assert!(defaults.home_artwork);

    // Layer-overridable stream settings vs global app settings.
    assert!(DESKTOP_OVERRIDE_KEYS.contains(&"pointer_region_lock"));
    assert!(DESKTOP_OVERRIDE_KEYS.contains(&"floating_stream_button"));
    assert!(!DESKTOP_OVERRIDE_KEYS.contains(&"minimize_to_tray"));
    assert!(!DESKTOP_OVERRIDE_KEYS.contains(&"disable_ui_gamepad"));
    assert!(!DESKTOP_OVERRIDE_KEYS.contains(&"home_artwork"));

    let mut custom = defaults;
    custom.minimize_to_tray = true;
    custom.pointer_region_lock = true;
    custom.disable_ui_gamepad = true;
    custom.floating_stream_button = true;
    let decoded: Settings = serde_json::from_str(&serde_json::to_string(&custom).unwrap()).unwrap();
    assert_eq!(decoded, custom);
}
