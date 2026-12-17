//! The Bluetooth controllers of a device whose system has no screen to pair them: which are paired
//! and connected, a search for new ones, pairing and forgetting. The platform hands in a
//! [`BluetoothSource`] once it knows the device can do it (`nightjar-webos`'s `bluetooth.rs`);
//! without one nothing of this shows. One request at a time on a worker thread.

use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::hosts::Waker;
use crate::strings::{tr, trf};

/// How often the controllers are read again while they show.
pub const POLL: Duration = Duration::from_secs(2);

/// A controller the device is paired with, or that a search found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pad {
    pub address: String,
    pub name: String,
    pub paired: bool,
    pub connected: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    /// A search runs; the device ends it on its own.
    pub searching: bool,
    /// Controllers only: what else the device is paired with is not this page's to forget.
    pub pads: Vec<Pad>,
}

/// The device's own Bluetooth; a fake in tests. Every call may wait for the device's answer.
pub trait BluetoothSource: Send + Sync {
    fn status(&self) -> Result<Status, String>;
    fn search(&self, on: bool) -> Result<(), String>;
    /// Pairs and connects a controller a search found.
    fn pair(&self, address: &str) -> Result<(), String>;
    fn forget(&self, address: &str) -> Result<(), String>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Job {
    Read,
    Search,
    StopSearch,
    Pair(Pad),
    Forget(Pad),
}

impl Job {
    fn run(&self, source: &dyn BluetoothSource) -> Result<(), String> {
        match self {
            Job::Read => Ok(()),
            Job::Search => source.search(true),
            Job::StopSearch => source.search(false),
            Job::Pair(pad) => source.pair(&pad.address),
            Job::Forget(pad) => source.forget(&pad.address),
        }
    }

    /// What the page says when it did not work. The source logs the device's own words.
    fn failure(&self) -> String {
        match self {
            Job::Pair(pad) => trf("Could not pair with {}. Put it in pairing mode and try again.", &[&pad.name]),
            Job::Forget(pad) => trf("Could not forget {}.", &[&pad.name]),
            Job::Read | Job::Search | Job::StopSearch => tr("Bluetooth isn’t answering. Try again, or restart this device.").to_owned(),
        }
    }
}

/// How a job went, and the controllers after it.
struct Answer {
    done: Result<(), String>,
    status: Result<Status, String>,
}

#[derive(Default)]
pub struct BluetoothPanel {
    source: Option<(Arc<dyn BluetoothSource>, Waker)>,
    /// The last answer; None until the first one.
    status: Option<Status>,
    running: Option<(Job, Receiver<Answer>)>,
    /// What was chosen while a read was on its way.
    next: Option<Job>,
    read_at: Option<Instant>,
    /// A search ran on this visit: what it found is listed, and that it found nothing is said.
    searched: bool,
    error: Option<String>,
    /// The page changed under the focus: its main button takes it.
    settled: bool,
}

impl BluetoothPanel {
    /// The device can pair controllers; `waker` draws a frame when an answer lands.
    pub fn offer(&mut self, source: Arc<dyn BluetoothSource>, waker: Waker) {
        *self = Self { source: Some((source, waker)), ..Self::default() };
    }

    pub fn offered(&self) -> bool {
        self.source.is_some()
    }

    /// Whether the device answered yet.
    pub fn loaded(&self) -> bool {
        self.status.is_some()
    }

    pub fn searching(&self) -> bool {
        self.current().is_some_and(|job| *job == Job::Search) || self.status.as_ref().is_some_and(|s| s.searching)
    }

    pub fn searched(&self) -> bool {
        self.searched
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    fn pads(&self) -> impl Iterator<Item = &Pad> {
        self.status.iter().flat_map(|s| &s.pads)
    }

    /// The paired controllers, the connected ones first.
    pub fn paired(&self) -> Vec<Pad> {
        let mut pads: Vec<Pad> = self.pads().filter(|p| p.paired).cloned().collect();
        pads.sort_by_key(|p| !p.connected);
        pads
    }

    /// What this visit's search found.
    pub fn found(&self) -> Vec<Pad> {
        self.pads().filter(|p| self.searched && !p.paired).cloned().collect()
    }

    /// What was chosen and is not done yet.
    fn current(&self) -> Option<&Job> {
        self.next.as_ref().or(self.running.as_ref().map(|(job, _)| job))
    }

    /// Whether `address` is being paired now.
    pub fn pairing(&self, address: &str) -> bool {
        matches!(self.current(), Some(Job::Pair(pad)) if pad.address == address)
    }

    pub fn take_settled(&mut self) -> bool {
        std::mem::take(&mut self.settled)
    }

    /// Starts `job`, after a read that is on its way; does nothing while another one runs.
    pub fn start(&mut self, job: Job) {
        let Some((source, waker)) = &self.source else { return };
        match &self.running {
            Some((Job::Read | Job::Search, _)) => {
                if job != Job::Read {
                    self.next = Some(job);
                }
                return;
            }
            Some(_) => return,
            None => {}
        }
        if job != Job::Read {
            self.error = None;
        }
        self.searched |= job == Job::Search;
        let (sender, answers) = channel();
        let (source, waker, work) = (source.clone(), waker.clone(), job.clone());
        let started = std::thread::Builder::new().name("bluetooth".into()).spawn(move || {
            let done = work.run(&*source);
            let _ = sender.send(Answer { done, status: source.status() });
            waker();
        });
        match started {
            Ok(_) => self.running = Some((job, answers)),
            Err(_) => self.error = Some(job.failure()),
        }
    }

    /// Takes in what the worker found and reads again while the controllers show (`shown`).
    /// Leaving the `page` ends its search. How soon the next read is due, if any.
    pub fn poll(&mut self, page: bool, shown: bool) -> Option<Duration> {
        self.source.as_ref()?;
        if let Some((job, answers)) = &self.running {
            match answers.try_recv() {
                Ok(answer) => {
                    let job = job.clone();
                    self.running = None;
                    self.take(&job, answer);
                }
                Err(TryRecvError::Disconnected) => {
                    self.error = Some(job.failure());
                    self.running = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if !page {
            self.error = None;
            self.settled = false;
            if std::mem::take(&mut self.searched) {
                self.start(Job::StopSearch);
            }
        }
        if self.running.is_none()
            && let Some(job) = self.next.take()
        {
            self.start(job);
        }
        if !shown {
            return None;
        }
        if self.running.is_none() && self.read_at.is_none_or(|at| at.elapsed() >= POLL) {
            self.start(Job::Read);
        }
        Some(POLL)
    }

    fn take(&mut self, job: &Job, answer: Answer) {
        let found_none = self.found().is_empty();
        self.read_at = Some(Instant::now());
        let failed = match answer.status {
            Ok(status) => {
                self.status = Some(status);
                answer.done.is_err()
            }
            // The page still offers a search, which says whether Bluetooth is back.
            Err(_) => {
                self.status.get_or_insert_default().searching = false;
                true
            }
        };
        if failed {
            self.error = Some(job.failure());
        } else if self.error.as_deref() == Some(Job::Read.failure().as_str()) {
            // It answers again.
            self.error = None;
        }
        self.settled |= *job != Job::Read || (found_none && !self.found().is_empty());
    }
}

#[cfg(test)]
pub(crate) mod tests;
