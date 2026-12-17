//! Bluetooth controllers over the TV's own HID host, which pairs its remote: webOS has a screen
//! for remotes and speakers only (Settings' Controller page, `nightjar_desktop_ui::bluetooth_page`).
//! A paired controller arrives as any other through SDL.

use std::time::Duration;

use nightjar_desktop_ui::bluetooth_page::{BluetoothSource, Pad, Status};
use serde_json::{Value, json};

const REPLY: Duration = Duration::from_secs(8);
/// Pairing waits for the controller, and so does connecting to it.
const PAIRING: Duration = Duration::from_secs(45);
const CONNECTING: Duration = Duration::from_secs(30);

/// The TV's system bus (`luna`); a fake in tests.
pub trait Bus: Send + Sync {
    /// One request to the Bluetooth service and its reply.
    fn call(&self, method: &str, request: Value, wait: Duration) -> Result<Value, String>;
    /// A subscription: `each` gets every reply until it says the request is done (true).
    fn follow(&self, method: &str, request: Value, wait: Duration, each: &mut dyn FnMut(Value) -> Result<bool, String>) -> Result<(), String>;
    fn log(&self, line: &str);
}

/// What a reply of the service says of the request.
fn checked(reply: Value) -> Result<Value, String> {
    if reply["returnValue"] == true {
        return Ok(reply);
    }
    Err(format!("{} ({})", reply["errorText"].as_str().unwrap_or("no reason given"), reply["errorCode"]))
}

/// Whether the Bluetooth class of device names a controller: a peripheral that is a joystick or a
/// gamepad. Remotes, headphones and phones are not.
fn is_controller(class: u64) -> bool {
    const PERIPHERAL: u64 = 5;
    const JOYSTICK: u64 = 1;
    const GAMEPAD: u64 = 2;
    (class >> 8) & 0x1f == PERIPHERAL && matches!((class >> 2) & 0x0f, JOYSTICK | GAMEPAD)
}

pub struct Bluetooth<B>(B);

impl<B: Bus> Bluetooth<B> {
    /// The TV's Bluetooth where it can be a controller's host; None on a TV without.
    pub fn open(bus: B) -> Option<Self> {
        let bluetooth = Self(bus);
        match bluetooth.ask("/adapter/queryAvailable", json!({})) {
            Ok(reply) => {
                let classes = reply["adapters"].as_array().into_iter().flatten().flat_map(|a| a["serviceClasses"].as_array().into_iter().flatten());
                let host = classes.into_iter().any(|c| c["mnemonic"] == "HID-host");
                host.then_some(bluetooth)
            }
            Err(e) => {
                bluetooth.0.log(&format!("bluetooth: no controller pairing on this TV: {e}"));
                None
            }
        }
    }

    fn ask(&self, method: &str, request: Value) -> Result<Value, String> {
        self.0.call(method, request, REPLY).and_then(checked)
    }

    fn searching(&self) -> Result<bool, String> {
        let reply = self.ask("/adapter/getStatus", json!({}))?;
        Ok(reply["adapters"].as_array().into_iter().flatten().any(|a| a["discovering"] == true))
    }

    fn connected(&self, address: &str) -> bool {
        self.ask("/hid/getStatus", json!({ "address": address })).is_ok_and(|reply| reply["connected"] == true)
    }

    /// The controllers among the devices the TV knows, paired or found by a search.
    fn pads(&self) -> Result<Vec<Pad>, String> {
        let reply = self.ask("/device/getStatus", json!({}))?;
        let devices = reply["devices"].as_array().into_iter().flatten();
        Ok(devices
            .filter(|d| is_controller(d["classOfDevice"].as_u64().unwrap_or(0)))
            .filter_map(|d| {
                let address = d["address"].as_str()?.to_owned();
                // The name may come after the address.
                let name = d["name"].as_str().map(str::trim).filter(|n| !n.is_empty()).unwrap_or(&address).to_owned();
                let paired = d["paired"] == true;
                Some(Pad { connected: paired && self.connected(&address), address, name, paired })
            })
            .collect())
    }

    fn pair_and_connect(&self, address: &str) -> Result<(), String> {
        // The TV does not reach a controller while it searches. With no search this fails.
        let _ = self.ask("/adapter/cancelDiscovery", json!({}));
        self.0.follow("/adapter/pair", json!({ "address": address, "subscribe": true }), PAIRING, &mut |reply| {
            let reply = checked(reply)?;
            // A controller shows no code to compare: it was chosen by name, so it is accepted.
            match reply["request"].as_str() {
                Some("confirmPasskey") => self.ask("/adapter/supplyPasskeyConfirmation", json!({ "address": address, "accept": true })).map(|_| false),
                Some("enterPinCode") => self.ask("/adapter/supplyPinCode", json!({ "address": address, "pin": "0000" })).map(|_| false),
                Some("endPairing") => Ok(true),
                _ => Ok(false),
            }
        })?;
        if !self.pads()?.iter().any(|p| p.address == address && p.paired) {
            return Err("the TV does not list it as paired".into());
        }
        if !self.connected(address) {
            self.0.call("/hid/connect", json!({ "address": address }), CONNECTING).and_then(checked)?;
        }
        Ok(())
    }

    fn logged<T>(&self, what: &str, done: Result<T, String>) -> Result<T, String> {
        if let Err(e) = &done {
            self.0.log(&format!("bluetooth: {what} failed: {e}"));
        }
        done
    }
}

impl<B: Bus> BluetoothSource for Bluetooth<B> {
    fn status(&self) -> Result<Status, String> {
        let status = self.searching().and_then(|searching| Ok(Status { searching, pads: self.pads()? }));
        self.logged("reading the controllers", status)
    }

    fn search(&self, on: bool) -> Result<(), String> {
        let done = self.searching().and_then(|searching| {
            // Asking for what is so already is refused.
            if searching == on {
                return Ok(());
            }
            self.ask(if on { "/adapter/startDiscovery" } else { "/adapter/cancelDiscovery" }, json!({})).map(|_| ())
        });
        self.logged("the search", done)
    }

    fn pair(&self, address: &str) -> Result<(), String> {
        let done = self.pair_and_connect(address);
        self.logged("pairing", done)
    }

    fn forget(&self, address: &str) -> Result<(), String> {
        // Off already, it has no connection to end.
        let _ = self.ask("/hid/disconnect", json!({ "address": address }));
        let done = self.ask("/adapter/unpair", json!({ "address": address })).map(|_| ());
        self.logged("forgetting a controller", done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const PAD: &str = "e4:17:d8:00:00:01";

    /// The service as a TV with a paired remote, headphones and phone answers, `pads` beside them:
    /// address, name, paired, connected.
    #[derive(Default)]
    struct Tv {
        pads: Mutex<Vec<(String, String, bool, bool)>>,
        searching: Mutex<bool>,
        /// What pairing asks on its way.
        asks: Vec<&'static str>,
        refuse: Option<&'static str>,
        no_hid: bool,
        calls: Mutex<Vec<String>>,
        logged: Mutex<Vec<String>>,
    }

    impl Bus for &Tv {
        fn call(&self, method: &str, request: Value, _: Duration) -> Result<Value, String> {
            self.calls.lock().unwrap().push(method.into());
            if self.refuse == Some(method) {
                return Ok(json!({ "returnValue": false, "errorCode": 7, "errorText": "busy" }));
            }
            let mut pads = self.pads.lock().unwrap();
            let pad = pads.iter_mut().find(|p| request["address"] == p.0.as_str());
            Ok(match method {
                "/adapter/queryAvailable" => {
                    let mnemonic = if self.no_hid { "A2DP" } else { "HID-host" };
                    json!({ "returnValue": true, "adapters": [{ "serviceClasses": [{ "mnemonic": "SPP" }, { "mnemonic": mnemonic }] }] })
                }
                "/adapter/getStatus" => json!({ "returnValue": true, "adapters": [{ "discovering": *self.searching.lock().unwrap() }] }),
                "/adapter/startDiscovery" | "/adapter/cancelDiscovery" => {
                    *self.searching.lock().unwrap() = method == "/adapter/startDiscovery";
                    json!({ "returnValue": true })
                }
                "/device/getStatus" => {
                    let mut devices = vec![
                        json!({ "address": "aa:00:00:00:00:01", "name": "LGE MR19", "paired": true, "classOfDevice": 7936 }),
                        json!({ "address": "aa:00:00:00:00:02", "name": "Headphones", "paired": true, "classOfDevice": 2376708 }),
                        json!({ "address": "aa:00:00:00:00:03", "name": "Phone", "paired": true, "classOfDevice": 5898764 }),
                    ];
                    devices.extend(pads.iter().map(|(address, name, paired, _)| json!({ "address": address, "name": name, "paired": paired, "classOfDevice": 9480 })));
                    json!({ "returnValue": true, "devices": devices })
                }
                "/hid/getStatus" => json!({ "returnValue": true, "connected": pad.is_some_and(|p| p.3) }),
                "/hid/connect" | "/hid/disconnect" => {
                    pad.expect("a known controller").3 = method == "/hid/connect";
                    json!({ "returnValue": true })
                }
                "/adapter/unpair" => {
                    pads.retain(|p| request["address"] != p.0.as_str());
                    json!({ "returnValue": true })
                }
                _ => json!({ "returnValue": true }),
            })
        }

        fn follow(&self, method: &str, request: Value, _: Duration, each: &mut dyn FnMut(Value) -> Result<bool, String>) -> Result<(), String> {
            assert_eq!(method, "/adapter/pair");
            assert!(!*self.searching.lock().unwrap(), "no pairing while the TV searches");
            for ask in &self.asks {
                assert!(!each(json!({ "returnValue": true, "request": ask }))?);
            }
            if self.refuse == Some(method) {
                each(json!({ "returnValue": false, "errorCode": 1, "errorText": "timed out" }))?;
            }
            self.pads.lock().unwrap().iter_mut().find(|p| request["address"] == p.0.as_str()).expect("a found controller").2 = true;
            assert!(each(json!({ "returnValue": true, "request": "endPairing" }))?);
            Ok(())
        }

        fn log(&self, line: &str) {
            self.logged.lock().unwrap().push(line.into());
        }
    }

    fn tv(paired: bool, connected: bool) -> Tv {
        Tv { pads: Mutex::new(vec![(PAD.into(), "8BitDo Ultimate".into(), paired, connected)]), ..Tv::default() }
    }

    fn made(tv: &Tv, method: &str) -> usize {
        tv.calls.lock().unwrap().iter().filter(|c| *c == method).count()
    }

    #[test]
    fn lists_controllers_and_nothing_else_the_tv_is_paired_with() {
        let tv = tv(true, true);
        let status = Bluetooth(&tv).status().unwrap();
        assert_eq!(status, Status { searching: false, pads: vec![Pad { address: PAD.into(), name: "8BitDo Ultimate".into(), paired: true, connected: true }] });
    }

    #[test]
    fn a_controller_without_a_name_yet_goes_by_its_address() {
        let tv = tv(false, false);
        tv.pads.lock().unwrap()[0].1 = " ".into();
        assert_eq!(Bluetooth(&tv).pads().unwrap()[0].name, PAD);
    }

    #[test]
    fn offered_only_where_the_tv_hosts_controllers() {
        assert!(Bluetooth::open(&Tv::default()).is_some());
        assert!(Bluetooth::open(&Tv { no_hid: true, ..Tv::default() }).is_none());
        let refuses = Tv { refuse: Some("/adapter/queryAvailable"), ..Tv::default() };
        assert!(Bluetooth::open(&refuses).is_none());
        assert!(refuses.logged.lock().unwrap()[0].contains("busy (7)"));
    }

    #[test]
    fn pairing_ends_the_search_answers_the_controller_and_connects() {
        let tv = Tv { asks: vec!["confirmPasskey", "enterPinCode"], searching: Mutex::new(true), ..tv(false, false) };
        Bluetooth(&tv).pair(PAD).unwrap();
        assert_eq!(made(&tv, "/adapter/supplyPasskeyConfirmation"), 1);
        assert_eq!(made(&tv, "/adapter/supplyPinCode"), 1);
        let pad = Bluetooth(&tv).pads().unwrap().remove(0);
        assert!(pad.paired && pad.connected);
    }

    #[test]
    fn a_refused_pairing_is_said_and_logged() {
        let tv = Tv { refuse: Some("/adapter/pair"), ..tv(false, false) };
        assert_eq!(Bluetooth(&tv).pair(PAD), Err("timed out (1)".into()));
        assert_eq!(*tv.logged.lock().unwrap(), ["bluetooth: pairing failed: timed out (1)"]);
        assert_eq!(made(&tv, "/hid/connect"), 0);
    }

    #[test]
    fn forgetting_unpairs_a_connected_controller_and_one_that_is_off() {
        for refuse in [None, Some("/hid/disconnect")] {
            let tv = Tv { refuse, ..tv(true, refuse.is_none()) };
            Bluetooth(&tv).forget(PAD).unwrap();
            assert!(Bluetooth(&tv).pads().unwrap().is_empty());
        }
    }

    #[test]
    fn a_search_that_runs_is_not_started_again() {
        let tv = tv(false, false);
        for (on, starts, stops) in [(true, 1, 0), (true, 1, 0), (false, 1, 1), (false, 1, 1)] {
            Bluetooth(&tv).search(on).unwrap();
            assert_eq!((made(&tv, "/adapter/startDiscovery"), made(&tv, "/adapter/cancelDiscovery")), (starts, stops));
            assert_eq!(Bluetooth(&tv).status().unwrap().searching, on);
        }
    }
}
