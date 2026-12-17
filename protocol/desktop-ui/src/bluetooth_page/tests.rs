use super::*;
use std::sync::Mutex;

/// A device whose answers the test sets.
#[derive(Default)]
pub(crate) struct FakeBluetooth {
    pub(crate) status: Mutex<Status>,
    pub(crate) calls: Mutex<Vec<String>>,
    /// Every request fails, or none does.
    pub(crate) broken: Mutex<bool>,
    /// A search finds this one.
    pub(crate) nearby: Option<Pad>,
}

pub(crate) fn pad(name: &str, paired: bool, connected: bool) -> Pad {
    Pad { address: format!("00:00:{name}"), name: name.into(), paired, connected }
}

impl FakeBluetooth {
    pub(crate) fn with(pads: Vec<Pad>) -> Self {
        Self { status: Mutex::new(Status { searching: false, pads }), ..Self::default() }
    }

    fn answer(&self, call: String) -> Result<(), String> {
        self.calls.lock().unwrap().push(call);
        if *self.broken.lock().unwrap() { Err("no answer".into()) } else { Ok(()) }
    }

    pub(crate) fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

impl BluetoothSource for FakeBluetooth {
    fn status(&self) -> Result<Status, String> {
        if *self.broken.lock().unwrap() { Err("no answer".into()) } else { Ok(self.status.lock().unwrap().clone()) }
    }

    fn search(&self, on: bool) -> Result<(), String> {
        self.answer(format!("search {on}"))?;
        let mut status = self.status.lock().unwrap();
        status.searching = on;
        if on {
            status.pads.extend(self.nearby.clone());
        }
        Ok(())
    }

    fn pair(&self, address: &str) -> Result<(), String> {
        self.answer(format!("pair {address}"))?;
        let mut status = self.status.lock().unwrap();
        status.searching = false;
        let pad = status.pads.iter_mut().find(|p| p.address == address).expect("a known controller");
        (pad.paired, pad.connected) = (true, true);
        Ok(())
    }

    fn forget(&self, address: &str) -> Result<(), String> {
        self.answer(format!("forget {address}"))?;
        self.status.lock().unwrap().pads.retain(|p| p.address != address);
        Ok(())
    }
}

fn panel(source: FakeBluetooth) -> (Arc<FakeBluetooth>, BluetoothPanel) {
    let source = Arc::new(source);
    let mut panel = BluetoothPanel::default();
    panel.offer(source.clone(), Arc::new(|| {}));
    (source, panel)
}

impl BluetoothPanel {
    /// Polls until nothing runs or waits.
    pub(crate) fn finish(&mut self, page: bool) {
        for _ in 0..500 {
            self.poll(page, true);
            if self.running.is_none() && self.next.is_none() {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("the worker did not answer");
    }

    /// The next poll reads again.
    pub(crate) fn expire(&mut self) {
        self.read_at = None;
    }
}

#[test]
fn nothing_runs_where_the_platform_offers_nothing() {
    let mut panel = BluetoothPanel::default();
    panel.start(Job::Search);
    assert_eq!(panel.poll(true, true), None);
    assert!(!panel.offered() && !panel.loaded() && !panel.searching());
}

#[test]
fn it_reads_only_while_the_controllers_show() {
    let (_, mut panel) = panel(FakeBluetooth::with(vec![pad("Off", true, false), pad("On", true, true), pad("New", false, false)]));
    assert_eq!(panel.poll(false, false), None);
    assert!(panel.running.is_none());
    panel.finish(false);
    assert_eq!(panel.paired().iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["On", "Off"]);
    assert!(panel.found().is_empty(), "what an earlier search left is not offered");
}

#[test]
fn a_choice_during_a_read_runs_after_it() {
    let (source, mut panel) = panel(FakeBluetooth { nearby: Some(pad("New", false, false)), ..FakeBluetooth::default() });
    panel.poll(true, true);
    panel.start(Job::Search);
    assert!(panel.searching());
    panel.finish(true);
    assert_eq!(source.calls(), ["search true"]);
    assert_eq!(panel.found(), [pad("New", false, false)]);
    assert!(panel.take_settled() && !panel.take_settled());
}

#[test]
fn pairing_moves_it_to_the_paired_ones() {
    let (_, mut panel) = panel(FakeBluetooth { nearby: Some(pad("New", false, false)), ..FakeBluetooth::default() });
    panel.start(Job::Search);
    panel.finish(true);
    let new = panel.found().remove(0);
    panel.start(Job::Pair(new.clone()));
    assert!(panel.pairing(&new.address));
    panel.finish(true);
    assert!(!panel.pairing(&new.address) && panel.found().is_empty());
    assert_eq!(panel.paired(), [pad("New", true, true)]);
}

#[test]
fn leaving_the_page_ends_its_search() {
    let (source, mut panel) = panel(FakeBluetooth::default());
    panel.start(Job::Search);
    panel.finish(true);
    panel.finish(false);
    assert_eq!(source.calls(), ["search true", "search false"]);
    assert!(!panel.searching() && !panel.searched());
    panel.expire();
    panel.finish(false);
    assert_eq!(source.calls().len(), 2, "a later visit to Settings only reads");
}

#[test]
fn a_failure_is_said_until_the_next_choice() {
    let (source, mut panel) = panel(FakeBluetooth::with(vec![pad("Mine", true, true)]));
    panel.finish(true);
    *source.broken.lock().unwrap() = true;
    panel.start(Job::Forget(pad("Mine", true, true)));
    panel.finish(true);
    assert_eq!(panel.error(), Some("Could not forget Mine."));
    assert_eq!(panel.paired().len(), 1);
    *source.broken.lock().unwrap() = false;
    panel.expire();
    panel.finish(true);
    assert!(panel.error().is_some(), "a read does not take it back");
    panel.start(Job::Forget(pad("Mine", true, true)));
    panel.finish(true);
    assert!(panel.error().is_none() && panel.paired().is_empty());
}

#[test]
fn a_device_that_does_not_answer_can_be_asked_again() {
    let (source, mut panel) = panel(FakeBluetooth::default());
    *source.broken.lock().unwrap() = true;
    panel.finish(true);
    assert!(panel.loaded() && panel.error().is_some());
    *source.broken.lock().unwrap() = false;
    panel.expire();
    panel.finish(true);
    assert!(panel.error().is_none());
}
