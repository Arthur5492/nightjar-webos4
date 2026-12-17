//! The Bluetooth controllers page, and the capsule beside Settings' Controller title that opens it
//! (`crate::bluetooth_page`). Only where the platform offers Bluetooth pairing.

use super::*;
use crate::bluetooth_page::{BluetoothPanel, Job, Pad};

impl Launcher {
    /// Whether the Controller section, with the capsule beside its title, is what shows.
    pub(super) fn bluetooth_link_shown(&self) -> bool {
        self.bluetooth.offered() && self.screen == Screen::Settings && self.settings_view.section == en("Controller") && self.settings_view.query.trim().is_empty()
    }

    /// The capsule at the end of the title's line `title`: the controller in use, or what to do
    /// with none. `first`: it takes the focus the rows under it were given.
    pub(super) fn bluetooth_link(&mut self, ui: &mut Ui, title: Rect, first: bool, commands: &mut Vec<Command>) -> bool {
        if !self.bluetooth.loaded() {
            return false;
        }
        let pad = self.bluetooth.paired().into_iter().next();
        let (words, connected) = match &pad {
            Some(pad) => (pad.name.as_str(), Some(pad.connected)),
            None => (tr("Pair a controller"), None),
        };
        let response = chrome::pad_capsule(ui, title, words, connected);
        self.focus_item(&response, "bluetooth-link", false);
        if first {
            response.request_focus();
        }
        if response.clicked() {
            commands.push(Command::SaveSettings);
            self.open(Screen::BluetoothControllers);
            // With nothing paired there is one thing to do there.
            if pad.is_none() {
                self.bluetooth.start(Job::Search);
            }
        }
        true
    }

    pub(super) fn bluetooth_page(&mut self, ui: &mut Ui) {
        let mut focus = std::mem::take(&mut self.focus_screen) | self.bluetooth.take_settled();
        let panel = &self.bluetooth;
        let mut job = None;
        column(ui, SETTINGS_W, |ui| {
            let paired = panel.paired();
            if !paired.is_empty() {
                section(ui, "Paired");
                for pad in paired {
                    let state = if pad.connected { en("Connected") } else { en("Not connected. Turn it on, or forget it to pair it again.") };
                    row(ui, &pad.name, state, |ui| {
                        let forget = pad_button(ui, &pad, en("Forget"), Tone::Quiet);
                        if forget.clicked() {
                            job = Some(Job::Forget(pad.clone()));
                        }
                        forget
                    });
                }
            }
            section(ui, "Add a controller");
            for pad in panel.found() {
                let pairing = panel.pairing(&pad.address);
                let state = if pairing { en("Pairing… Keep the controller on.") } else { en("Ready to pair") };
                row(ui, &pad.name, state, |ui| {
                    // The row lays its control out from the right: the spinner goes left of it.
                    let pair = ui.add_enabled_ui(!pairing, |ui| pad_button(ui, &pad, en("Pair"), Tone::Primary)).inner;
                    if pairing {
                        spinner(ui, 10.0);
                    }
                    if std::mem::take(&mut focus) {
                        pair.request_focus();
                    }
                    if pair.clicked() {
                        job = Some(Job::Pair(pad.clone()));
                    }
                    pair
                });
            }
            let next = search_row(ui, panel, focus);
            job = job.take().or(next);
            if let Some(error) = panel.error() {
                ui.add_space(space::M);
                ui.label(RichText::new(error).font(regular(text::BODY)).color(ERROR));
            }
        });
        if let Some(job) = job {
            self.bluetooth.start(job);
        }
    }
}

/// The search and what it asks of the controller; its button starts it, or stops it.
fn search_row(ui: &mut Ui, panel: &BluetoothPanel, focus: bool) -> Option<Job> {
    let searching = panel.searching();
    let label = if searching {
        en("Searching…")
    } else if panel.searched() && panel.found().is_empty() {
        en("No controller found")
    } else {
        en("New controller")
    };
    let mut clicked = false;
    row(ui, label, en("Put the controller in pairing mode first."), |ui| {
        // One button whatever it says, so it keeps the focus.
        let words = if searching { tr("Stop") } else { tr("Search") };
        let button = button_with(ui, Some(Id::unique("bluetooth-search")), None, words, None, Tone::Quiet, Size::CONTROL);
        if searching {
            spinner(ui, 10.0);
        }
        if focus {
            button.request_focus();
        }
        clicked = button.clicked();
        button
    });
    clicked.then_some(if searching { Job::StopSearch } else { Job::Search })
}

/// A controller's button, known by the controller: the rows around it come and go.
fn pad_button(ui: &mut Ui, pad: &Pad, words: &'static str, tone: Tone) -> Response {
    button_with(ui, Some(Id::unique(("bluetooth", words, &pad.address))), None, tr(words), None, tone, Size::CONTROL)
}
