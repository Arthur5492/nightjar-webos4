//! The platform backup (`config::set_backup`, tvOS) keeps copies of the files that matter and
//! puts them back when the config directory was emptied. Its own test binary: the backup is
//! process-wide, and other tests' stores must not see it.

use std::collections::BTreeMap;
use std::sync::Mutex;

use nightjar_desktop_config::config::{self, Backup, Settings, Store};

static KEPT: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());

fn save(name: &str, bytes: &[u8]) -> bool {
    KEPT.lock().unwrap().insert(name.to_owned(), bytes.to_vec());
    true
}

fn load(name: &str) -> Option<Vec<u8>> {
    KEPT.lock().unwrap().get(name).cloned()
}

#[test]
fn an_emptied_config_directory_gets_its_kept_files_back() {
    config::set_backup(Backup { save, load });
    let dir = std::env::temp_dir().join(format!("nightjar-config-backup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let store = Store::at(dir.clone()).unwrap();
    let mut settings = Settings {
        width: 1280,
        ..Settings::default()
    };
    store.save_settings(&settings).unwrap();
    store.save_hosts(&[]).unwrap();
    store.save_recents(&[]).unwrap();
    let kept: Vec<String> = KEPT.lock().unwrap().keys().cloned().collect();
    assert_eq!(kept, ["hosts.json", "settings.json"], "recents are not worth a copy");

    // tvOS emptied Library/Caches while the app wasn't running.
    std::fs::remove_dir_all(&dir).unwrap();
    let store = Store::at(dir.clone()).unwrap();
    assert_eq!(store.settings().width, 1280);
    assert!(dir.join("hosts.json").is_file());
    assert!(!dir.join("recent.json").exists());

    // A file that is there is never replaced by its copy.
    settings.width = 1920;
    std::fs::write(
        dir.join("settings.json"),
        serde_json::to_string(&settings).unwrap(),
    )
    .unwrap();
    let store = Store::at(dir.clone()).unwrap();
    assert_eq!(store.settings().width, 1920);

    // A file written before there was a copy (an older build) gets one when the store opens.
    KEPT.lock().unwrap().remove("hosts.json");
    Store::at(dir.clone()).unwrap();
    assert!(KEPT.lock().unwrap().contains_key("hosts.json"));
    let _ = std::fs::remove_dir_all(&dir);
}
