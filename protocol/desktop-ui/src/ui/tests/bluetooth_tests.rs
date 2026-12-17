//! The Bluetooth controllers page and the capsule beside Settings' Controller title.

use super::*;
use crate::bluetooth_page::tests::{FakeBluetooth, pad};
use crate::bluetooth_page::Pad;

const NAME: &str = "8BitDo Ultimate";

/// Settings' Controller section on a device with these controllers; one named New is nearby.
fn controller_section(pads: Vec<Pad>, width: f32) -> (Arc<FakeBluetooth>, Frames) {
    let mut f = Frames::new(record("PC", true, false), Reach::Online);
    f.size = vec2(width, 800.0);
    f.l.tv = true;
    let source = Arc::new(FakeBluetooth { nearby: Some(pad("New", false, false)), ..FakeBluetooth::with(pads) });
    f.l.bluetooth.offer(source.clone(), Arc::new(|| {}));
    f.l.settings_view.section = "Controller";
    f.l.go(Screen::Settings);
    f.settle();
    read(&mut f);
    (source, f)
}

/// The worker's answer, drawn.
fn read(f: &mut Frames) {
    f.l.bluetooth.finish(f.l.screen == Screen::BluetoothControllers);
    f.settle();
}

fn focused(f: &Frames) -> Option<Id> {
    f.ctx.memory(|m| m.focused())
}

fn capsule() -> Id {
    Id::unique("pad-capsule")
}

fn place(f: &Frames, words: &str) -> Rect {
    f.placed.iter().filter(|(t, ..)| t == words).map(|p| p.1).max_by(|a, b| a.height().total_cmp(&b.height())).unwrap_or_else(|| panic!("{words:?} is not drawn: {:?}", f.drawn))
}

fn drawn(f: &Frames, words: &str) -> bool {
    f.drawn.iter().any(|t| t == words)
}

#[test]
fn the_capsule_says_which_controller_and_moves_nothing() {
    let (_, f) = controller_section(vec![pad(NAME, true, true)], 1280.0);
    let title = place(&f, "Controller");
    let rect = f.ctx.read_response(capsule()).expect("the capsule").rect;
    assert!(drawn(&f, NAME));
    assert!((rect.center().y - title.center().y).abs() < 1.0);
    let first = |f: &Frames| f.placed.iter().map(|p| p.1.top()).filter(|top| *top > title.bottom()).fold(f32::MAX, f32::min);
    let mut plain = Frames::new(record("PC", true, false), Reach::Online);
    plain.size = f.size;
    plain.l.tv = true;
    plain.l.settings_view.section = "Controller";
    plain.l.go(Screen::Settings);
    plain.settle();
    assert!(plain.ctx.read_response(capsule()).is_none(), "nothing without the platform's Bluetooth");
    assert_eq!(first(&f), first(&plain));
}

#[test]
fn the_capsule_is_only_on_the_controller_section() {
    let (_, mut f) = controller_section(vec![pad(NAME, true, false)], 1280.0);
    assert!(drawn(&f, &format!("{NAME} · Not connected")));
    f.l.settings_view.section = "Video";
    f.settle();
    assert!(!f.drawn.iter().any(|t| t.contains(NAME)));
}

#[test]
fn a_long_name_stays_on_the_page() {
    for width in [420.0, 720.0, 1280.0] {
        let (_, f) = controller_section(vec![pad(&"Long name ".repeat(12), true, true)], width);
        let rect = f.ctx.read_response(capsule()).expect("the capsule").rect;
        assert!(rect.left() > place(&f, "Controller").right() && rect.right() <= width, "{width}: {rect:?}");
    }
}

#[test]
fn a_remote_reaches_the_capsule_and_comes_back_to_it() {
    // A TV's window, with the sections as chips, and a wide one with the list beside the rows.
    for (width, into_rows) in [(960.0, Key::ArrowDown), (1600.0, Key::ArrowRight)] {
        let (_, mut f) = controller_section(vec![pad(NAME, true, true)], width);
        let entry = f.ctx.read_response(capsule()).map(|r| r.rect).expect("the capsule");
        // From the first row up to the capsule, over to the section and back in.
        for _ in 0..12 {
            if focused(&f) == Some(capsule()) { break; }
            f.press(Key::ArrowUp);
        }
        if focused(&f) != Some(capsule()) {
            f.press(Key::ArrowLeft);
            f.press(into_rows);
        }
        assert_eq!(focused(&f), Some(capsule()), "{width}");
        f.press(Key::ArrowLeft);
        assert_ne!(focused(&f), Some(capsule()), "{width}");
        f.press(into_rows);
        assert_eq!(focused(&f), Some(capsule()), "{width}");
        // Down goes on into the rows.
        f.press(Key::ArrowDown);
        let row = focused(&f).and_then(|id| f.ctx.read_response(id)).expect("a row's control").rect;
        assert!(row.top() >= entry.bottom() - 1.0, "{width}: {row:?}");
        f.press(Key::ArrowUp);
        assert_eq!(focused(&f), Some(capsule()), "{width}");
        let commands = f.press(Key::Enter);
        assert!(commands.iter().any(|c| matches!(c, Command::SaveSettings)));
        assert_eq!(f.l.screen, Screen::BluetoothControllers);
        f.press(Key::Escape);
        assert_eq!(f.l.screen, Screen::Settings);
        assert_eq!(focused(&f), Some(capsule()), "{width}: Back returns to it");
    }
}

#[test]
fn with_none_paired_the_capsule_searches_and_pairs_with_enter_alone() {
    let (source, mut f) = controller_section(Vec::new(), 960.0);
    assert!(drawn(&f, "Pair a controller"));
    f.ctx.memory_mut(|m| m.request_focus(capsule()));
    f.press(Key::Enter);
    read(&mut f);
    assert_eq!(source.calls(), ["search true"]);
    assert!(drawn(&f, "New") && drawn(&f, "Ready to pair") && drawn(&f, "Searching…"));
    // What was found takes the focus.
    f.press(Key::Enter);
    read(&mut f);
    assert_eq!(source.calls()[1], "pair 00:00:New");
    assert!(drawn(&f, "Paired") && drawn(&f, "Connected") && !drawn(&f, "Ready to pair"));
    // Nothing that undoes it is under the next press.
    f.press(Key::ArrowUp);
    f.press(Key::Enter);
    read(&mut f);
    assert_eq!(source.calls()[2], "forget 00:00:New");
    assert!(!drawn(&f, "Paired"));
}

#[test]
fn the_page_opens_on_the_search_not_on_forget() {
    let (source, mut f) = controller_section(vec![pad(NAME, true, false)], 960.0);
    f.ctx.memory_mut(|m| m.request_focus(capsule()));
    f.press(Key::Enter);
    read(&mut f);
    assert!(source.calls().is_empty());
    assert!(drawn(&f, "Paired") && drawn(&f, "Bluetooth controllers") && drawn(&f, "New controller"));
    assert_eq!(focused(&f), Some(Id::unique("bluetooth-search")));
    f.press(Key::Enter);
    read(&mut f);
    assert_eq!(source.calls(), ["search true"]);
    assert!(drawn(&f, "Stop"));
    f.press(Key::Escape);
    read(&mut f);
    assert_eq!(source.calls(), ["search true", "search false"]);
}

#[test]
#[ignore = "writes screenshots to NIGHTJAR_SHOTS"]
fn bluetooth_screenshots() {
    let dir = std::path::PathBuf::from(std::env::var_os("NIGHTJAR_SHOTS").expect("NIGHTJAR_SHOTS names a folder"));
    for (name, pads) in [("connected", vec![pad(NAME, true, true)]), ("off", vec![pad(NAME, true, false)]), ("none", Vec::new())] {
        crate::theme::own_palette();
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        let mut l = launcher(false, false);
        l.tv = true;
        let source = Arc::new(FakeBluetooth { nearby: Some(pad("Pro Controller", false, false)), ..FakeBluetooth::with(pads) });
        l.bluetooth.offer(source, Arc::new(|| {}));
        l.settings_view.section = "Controller";
        l.go(Screen::Settings);
        let mut f = Frames::over(ctx, l, Hosts::without_discovery(vec![record("windows-pc", true, true)], Arc::new(|| {})));
        // The TV's window: 1920×1080 at its zoom of 170 %.
        (f.size, f.native_ppp, f.shots) = (vec2(1920.0 / 1.7, 1080.0 / 1.7), 1.7, true);
        f.settle();
        read(&mut f);
        f.ctx.memory_mut(|m| m.request_focus(capsule()));
        f.settle();
        f.shoot(&dir, &format!("bluetooth-section-{name}"));
        f.press(Key::Enter);
        read(&mut f);
        f.shoot(&dir, &format!("bluetooth-page-{name}"));
    }
}
