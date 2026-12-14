//! Clipboard sync (`0x5508`) with a Rubylight PC that offered it: text, PNG images (inline
//! up to 60 KiB and out-of-band `KIND_REF = 3` over paired HTTPS above that), compound
//! text+image copies, and OS clipboard files (`KIND_FILES = 4` / `KIND_FILE_CHUNK_REQ = 5`)
//! travel both ways automatically on `Ctrl+C`/`Ctrl+V`.
//!
//! SDL reports clipboard updates (`SDL_EVENT_CLIPBOARD_UPDATE`), so nothing polls. Echo
//! suppression uses both Moonlight V+ token tracking (`nightjar_core::control::clipboard_sync`)
//! and canonical RGBA8 pixel / file-offer hashes so lossless OS re-encodes (Windows DIB <->
//! PNG, Linux Wayland `data-control`, macOS pasteboard) never bounce back.

use std::path::PathBuf;
use std::time::Instant;

use nightjar_core::control::ClientMessage;
use nightjar_core::control::clipboard_sync::{
    ClipboardItem, ClipboardSync, PendingLocal, PreparedLocal, Received, Refused,
};
use rubylight_protocol::clipboard_sync::{
    BlobRef, FileChunkRequest, FileOffer, Frame, INLINE_THRESHOLD_BYTES, MAX_BLOB_BYTES,
    MIME_FILE_OFFER, MIME_PNG, content_hash_file_offer, content_hash_text,
};

use crate::clipboard_files::{ClientStagingGuard, LocalFileOffer};
use crate::strings::tr;

/// Platform clipboard abstraction used by live clipboard sync (SDL3 + OS file helpers in
/// production; an in-memory fake in tests).
pub trait Clipboard {
    /// The text, empty while there is none.
    fn text(&self) -> Result<String, String>;
    fn set_text(&mut self, text: &str) -> Result<(), String>;
    /// Whether the clipboard currently holds local file references (`CF_HDROP`,
    /// `text/uri-list`, or Finder URLs).
    fn holds_files(&self) -> bool;
    /// Like [`Self::holds_files`], allowing the OS backend to skip background file-offer probes
    /// when `files_upload` is disabled.
    fn holds_files_for_sync(&self, files_upload: bool) -> bool {
        let _ = files_upload;
        self.holds_files()
    }

    /// Reads an image currently on the clipboard as PNG bytes, or `Ok(None)` if none.
    fn read_png(&self) -> Result<Option<Vec<u8>>, String> {
        Ok(None)
    }
    /// Writes a PNG image onto the clipboard.
    fn write_png(&mut self, _png: &[u8]) -> Result<(), String> {
        Err("image clipboard unsupported".into())
    }
    /// Writes an already-decoded/prepared image onto the clipboard (avoids re-decoding PNGs).
    fn write_prepared_png(
        &mut self,
        prepared: crate::clipboard::Prepared,
        png: &[u8],
    ) -> Result<(), String> {
        let _ = prepared;
        self.write_png(png)
    }
    /// Atomically writes both UTF-8 text and a PNG image onto the clipboard.
    fn write_text_and_png(&mut self, text: &str, _png: &[u8]) -> Result<(), String> {
        self.set_text(text)
    }
    /// Atomically writes UTF-8 text and an already-decoded/prepared image onto the clipboard.
    fn write_text_and_prepared_png(
        &mut self,
        text: &str,
        prepared: crate::clipboard::Prepared,
        png: &[u8],
    ) -> Result<(), String> {
        let _ = prepared;
        self.write_text_and_png(text, png)
    }
    /// Reads local file paths currently on the OS clipboard.
    fn read_files(&self) -> Result<Vec<PathBuf>, String> {
        Ok(Vec::new())
    }
    /// Writes local file paths onto the OS clipboard for native `Ctrl+V`/`Cmd+V`.
    fn write_files(&mut self, _paths: &[PathBuf]) -> Result<(), String> {
        Err("file clipboard unsupported".into())
    }
    /// Skip reading the local clipboard at stream start (on iOS 16+, reading `UIPasteboard`
    /// without a user paste action triggers the system "Allow Paste" permission prompt).
    fn skip_startup_baseline(&self) -> bool {
        false
    }
    /// Cheap metadata check before reading clipboard text (on iOS, checks `hasStrings` without
    /// prompting the user).
    fn should_read_text(&self) -> bool {
        true
    }
    /// Cheap metadata check before reading clipboard PNG image (on iOS, checks `hasImages`).
    fn should_read_png(&self) -> bool {
        true
    }
    /// Monotonic OS clipboard generation counter (`UIPasteboard.changeCount` on iOS) that avoids
    /// reading pasteboard content — and triggering iOS 16+ paste alert banners — when unchanged or
    /// reflecting our own write.
    fn change_count(&self) -> Option<i64> {
        None
    }
}

/// SDL3 + native OS clipboard backend. Main thread.
pub struct Sdl;

impl Clipboard for Sdl {
    #[cfg(windows)]
    fn holds_files(&self) -> bool {
        use windows::Win32::System::DataExchange::{
            IsClipboardFormatAvailable, RegisterClipboardFormatW,
        };
        use windows::core::w;
        const CF_HDROP: u32 = 15;
        let promised = [
            w!("FileGroupDescriptorW"),
            w!("FileGroupDescriptor"),
            w!("FileContents"),
            w!("FileNameW"),
            w!("Shell IDList Array"),
        ];
        // SAFETY: queries that leave the clipboard closed; the names are NUL-terminated.
        unsafe {
            IsClipboardFormatAvailable(CF_HDROP).is_ok()
                || promised.into_iter().any(|name| {
                    let format = RegisterClipboardFormatW(name);
                    format != 0 && IsClipboardFormatAvailable(format).is_ok()
                })
        }
    }

    #[cfg(not(windows))]
    fn holds_files(&self) -> bool {
        crate::clipboard_files::has_os_files()
    }

    #[cfg(not(windows))]
    fn holds_files_for_sync(&self, files_upload: bool) -> bool {
        crate::clipboard_files::has_os_files_with_probe(files_upload)
    }

    fn text(&self) -> Result<String, String> {
        use sdl3_sys::everything::*;
        // SAFETY: SDL returns a NUL-terminated buffer we free, or null on failure.
        unsafe {
            if !SDL_HasClipboardText() {
                return Ok(String::new());
            }
            let text = SDL_GetClipboardText();
            if text.is_null() {
                return Err(crate::sdl::error());
            }
            let value = std::ffi::CStr::from_ptr(text)
                .to_string_lossy()
                .into_owned();
            SDL_free(text.cast());
            Ok(value)
        }
    }

    fn set_text(&mut self, text: &str) -> Result<(), String> {
        use sdl3_sys::everything::*;
        let text = std::ffi::CString::new(text).map_err(|e| e.to_string())?;
        // SAFETY: a NUL-terminated string SDL copies.
        if unsafe { SDL_SetClipboardText(text.as_ptr()) } {
            Ok(())
        } else {
            Err(crate::sdl::error())
        }
    }

    fn read_png(&self) -> Result<Option<Vec<u8>>, String> {
        match crate::clipboard::read()? {
            Some(local) => crate::clipboard::to_png(local).map(Some),
            None => Ok(None),
        }
    }

    fn write_png(&mut self, png: &[u8]) -> Result<(), String> {
        let prepared = crate::clipboard::from_png(png)?;
        crate::clipboard::write(prepared)
    }

    fn write_prepared_png(
        &mut self,
        prepared: crate::clipboard::Prepared,
        _png: &[u8],
    ) -> Result<(), String> {
        crate::clipboard::write(prepared)
    }

    fn write_text_and_png(&mut self, text: &str, png: &[u8]) -> Result<(), String> {
        let prepared = crate::clipboard::from_png(png)?;
        crate::clipboard::write_text_and_image(text, prepared)
    }

    fn write_text_and_prepared_png(
        &mut self,
        text: &str,
        prepared: crate::clipboard::Prepared,
        _png: &[u8],
    ) -> Result<(), String> {
        crate::clipboard::write_text_and_image(text, prepared)
    }

    fn read_files(&self) -> Result<Vec<PathBuf>, String> {
        crate::clipboard_files::read_os_files()
    }

    fn write_files(&mut self, paths: &[PathBuf]) -> Result<(), String> {
        crate::clipboard_files::write_os_files(paths)
    }

    #[cfg(target_os = "ios")]
    fn skip_startup_baseline(&self) -> bool {
        true
    }

    #[cfg(target_os = "ios")]
    fn should_read_text(&self) -> bool {
        crate::ios_bridge::pasteboard_has_strings()
    }

    #[cfg(target_os = "ios")]
    fn should_read_png(&self) -> bool {
        crate::ios_bridge::pasteboard_has_image()
    }

    #[cfg(target_os = "ios")]
    fn change_count(&self) -> Option<i64> {
        Some(crate::ios_bridge::pasteboard_change_count())
    }
}

/// Out-of-band HTTPS or file-staging work to execute off the SDL main thread.
#[derive(Debug, PartialEq, Eq)]
pub enum AsyncAction {
    UploadBlob {
        mime: &'static str,
        data: Vec<u8>,
        companion_text: Option<String>,
        content_hash: Option<u64>,
    },
    DownloadBlob {
        blob_ref: BlobRef,
        companion_text: Option<String>,
    },
    DownloadFiles {
        offer: FileOffer,
    },
    ServeFileChunk {
        req: FileChunkRequest,
        path: PathBuf,
    },
    RejectFileChunk {
        ticket: String,
        reason: String,
    },
}

/// Result posted back to the SDL main thread via `Notice::ClipboardSyncAsync`.
pub enum AsyncDone {
    BlobUploaded {
        blob_ref: BlobRef,
        companion_text: Option<String>,
        content_hash: Option<u64>,
    },
    BlobDownloaded {
        mime: String,
        data: Vec<u8>,
        /// Pre-validated and decoded PNG + pixel hash produced off the SDL main thread.
        prepared: Option<(crate::clipboard::Prepared, u64)>,
        companion_text: Option<String>,
    },
    FilesDownloaded {
        staging: ClientStagingGuard,
        paths: Vec<PathBuf>,
        offer_hash: u64,
    },
    ChunkServed,
    Failed(String),
}

/// What the stream does after a clipboard step.
#[derive(Debug, Default, PartialEq)]
pub struct Step {
    pub sends: Vec<ClientMessage>,
    pub actions: Vec<AsyncAction>,
    /// Said once per kind of trouble.
    pub toast: Option<&'static str>,
    pending: Vec<PendingLocal>,
}

/// One stream's clipboard sync.
pub struct Sync<C> {
    clipboard: C,
    rules: ClipboardSync,
    /// Kinds of trouble already toasted.
    told: u8,
    /// Last synced image pixel hash (baseline, received, or sent) so late OS clipboard
    /// notifications beyond the 5 s echo window never bounce an already-synced image.
    last_pixel_hash: Option<u64>,
    /// Hash of an in-flight out-of-band upload so duplicate OS notifications do not double-upload.
    in_flight_upload_hash: Option<u64>,
    /// Active local OS file offer served on demand when the host sends `KIND_FILE_CHUNK_REQ`.
    active_local_offer: Option<LocalFileOffer>,
    /// RAII temp-staging directory for host-copied files currently on this device's clipboard.
    staging: Option<ClientStagingGuard>,
    /// Last observed `Clipboard::change_count()` (iOS `UIPasteboard.changeCount`) to avoid
    /// redundant reads and suppress echoes of our own writes without touching pasteboard contents.
    last_change_count: Option<i64>,
}

const TOLD_LARGE: u8 = 1;
const TOLD_WRITE: u8 = 2;
const TOLD_READ: u8 = 4;
const TOLD_IMAGE: u8 = 8;
const TOLD_REFUSED: u8 = 16;

impl<C: Clipboard> Sync<C> {
    /// Starts text-only clipboard sync (preserves existing default for hosts without image/file caps).
    #[cfg(test)]
    pub fn start(clipboard: C) -> (Self, ClientMessage) {
        Self::start_with_caps(clipboard, false, false, false)
    }

    /// Starts clipboard sync with negotiated image and directional OS file copy/paste capabilities.
    pub fn start_with_caps(
        clipboard: C,
        images: bool,
        files_upload: bool,
        files_download: bool,
    ) -> (Self, ClientMessage) {
        #[cfg(target_os = "linux")]
        crate::clipboard_files::configure_wayland_data_control();

        let mut rules = ClipboardSync::with_file_directions(images, files_upload, files_download);
        let mut last_pixel_hash = None;
        if clipboard.skip_startup_baseline() {
            // Avoid triggering iOS 16+ "Allow Paste" banner at stream start.
        } else if files_upload && clipboard.holds_files() {
            if let Ok(paths) = clipboard.read_files()
                && let Ok(offer) = LocalFileOffer::collect(&paths)
            {
                rules.baseline(Some(ClipboardItem::Files(offer.offer)));
            }
        } else {
            match clipboard.text() {
                Ok(text) => rules.baseline((!text.is_empty()).then_some(ClipboardItem::Text(text))),
                Err(error) => eprintln!(
                    "nightjar: clipboard sync: could not read the clipboard at the start: {error}"
                ),
            }
            if images && let Ok(Some(png)) = clipboard.read_png() {
                last_pixel_hash = crate::clipboard::png_pixel_hash(&png);
            }
        }
        let last_change_count = clipboard.change_count();
        let hello = rules.hello();
        (
            Self {
                clipboard,
                rules,
                told: 0,
                last_pixel_hash,
                in_flight_upload_hash: None,
                active_local_offer: None,
                staging: None,
                last_change_count,
            },
            hello,
        )
    }

    /// Clears any tracked in-flight upload hash (e.g., if the async worker could not dispatch).
    pub fn clear_in_flight_upload(&mut self) {
        self.in_flight_upload_hash = None;
    }

    fn tell(&mut self, kind: u8, toast: &'static str) -> Option<&'static str> {
        let first = self.told & kind == 0;
        self.told |= kind;
        first.then_some(toast)
    }

    /// The clipboard here changed.
    pub fn changed(&mut self, now: Instant) -> Step {
        if let Some(count) = self.clipboard.change_count() {
            if self.last_change_count == Some(count) {
                return Step::default();
            }
            self.last_change_count = Some(count);
        }
        // 1. OS clipboard files.
        if self.clipboard.holds_files_for_sync(self.rules.files_upload()) {
            self.last_pixel_hash = None;
            if !self.rules.files_upload() {
                eprintln!("nightjar: clipboard sync: copied files stay here; not synced");
                return Step::default();
            }
            let paths = match self.clipboard.read_files() {
                Ok(paths) if !paths.is_empty() => paths,
                Ok(_) => return Step::default(),
                Err(error) => {
                    eprintln!("nightjar: clipboard sync: could not read copied files: {error}");
                    return Step::default();
                }
            };
            let local_offer = match LocalFileOffer::collect(&paths) {
                Ok(offer) => offer,
                Err(error) => {
                    eprintln!("nightjar: clipboard sync: skipped copied files: {error}");
                    return Step::default();
                }
            };
            let offer_hash = content_hash_file_offer(&local_offer.offer);
            if self.rules.is_recent_hash(offer_hash, now) {
                return Step::default();
            }
            let json = local_offer.offer.encode_json().unwrap_or_default();
            if json.len() > INLINE_THRESHOLD_BYTES {
                if self.in_flight_upload_hash == Some(offer_hash) {
                    return Step::default();
                }
                self.in_flight_upload_hash = Some(offer_hash);
                self.active_local_offer = Some(local_offer);
                return Step {
                    actions: vec![AsyncAction::UploadBlob {
                        mime: MIME_FILE_OFFER,
                        data: json.into_bytes(),
                        companion_text: None,
                        content_hash: Some(offer_hash),
                    }],
                    ..Step::default()
                };
            }
            return match self
                .rules
                .prepare_local(ClipboardItem::Files(local_offer.offer.clone()), now)
            {
                PreparedLocal::Send(pending) => {
                    self.active_local_offer = Some(local_offer);
                    let msg = pending.message().clone();
                    Step {
                        sends: vec![msg],
                        pending: vec![pending],
                        ..Step::default()
                    }
                }
                PreparedLocal::Skip => Step::default(),
                PreparedLocal::TooLarge(_) => Step::default(),
            };
        }

        // 2. Text and/or PNG image.
        let text = if !self.clipboard.should_read_text() {
            String::new()
        } else {
            match self.clipboard.text() {
                Ok(text) => text,
                Err(error) => {
                    eprintln!("nightjar: clipboard sync: could not read the clipboard: {error}");
                    let toast = self.tell(
                        TOLD_READ,
                        tr("Clipboard sync could not read this device’s clipboard."),
                    );
                    return Step {
                        toast,
                        ..Step::default()
                    };
                }
            }
        };
        let png = if self.rules.images() && self.clipboard.should_read_png() {
            match self.clipboard.read_png() {
                Ok(png) => png,
                Err(error) => {
                    eprintln!("nightjar: clipboard sync: could not read image: {error}");
                    None
                }
            }
        } else {
            None
        };

        if let Some(png) = png {
            let pixel_hash = crate::clipboard::png_pixel_hash(&png);
            if pixel_hash.is_some() && pixel_hash == self.last_pixel_hash {
                return Step::default();
            }
            if pixel_hash.is_some_and(|h| self.rules.is_recent_hash(h, now)) {
                self.last_pixel_hash = pixel_hash;
                return Step::default();
            }
            if png.len() > MAX_BLOB_BYTES {
                self.last_pixel_hash = None;
                eprintln!(
                    "nightjar: clipboard sync: image of {} bytes exceeds limit",
                    png.len()
                );
                let toast = self.tell(
                    TOLD_LARGE,
                    tr("This copy is too large for clipboard sync. Send it with Send clipboard to PC."),
                );
                return Step {
                    toast,
                    ..Step::default()
                };
            }
            let companion_text = (!text.is_empty() && !text.contains('\0')).then_some(text);
            if png.len() <= INLINE_THRESHOLD_BYTES {
                if let Some(text) = companion_text
                    && let Some((tp, ip)) = self.rules.prepare_local_compound(
                        text,
                        ClipboardItem::Png(png.clone()),
                        now,
                    )
                {
                    self.last_pixel_hash = pixel_hash;
                    let sends = vec![tp.message().clone(), ip.message().clone()];
                    return Step {
                        sends,
                        pending: vec![tp, ip],
                        ..Step::default()
                    };
                }
                return match self.rules.prepare_local(ClipboardItem::Png(png), now) {
                    PreparedLocal::Send(pending) => {
                        self.last_pixel_hash = pixel_hash;
                        let msg = pending.message().clone();
                        Step {
                            sends: vec![msg],
                            pending: vec![pending],
                            ..Step::default()
                        }
                    }
                    PreparedLocal::Skip => Step::default(),
                    PreparedLocal::TooLarge(_) => Step::default(),
                };
            }
            // Large PNG (> 60 KiB): upload out-of-band via paired HTTPS and emit KIND_REF.
            if pixel_hash.is_some() && self.in_flight_upload_hash == pixel_hash {
                return Step::default();
            }
            self.in_flight_upload_hash = pixel_hash;
            return Step {
                actions: vec![AsyncAction::UploadBlob {
                    mime: MIME_PNG,
                    data: png,
                    companion_text,
                    content_hash: pixel_hash,
                }],
                ..Step::default()
            };
        }

        self.last_pixel_hash = None;
        match self.rules.prepare_local(ClipboardItem::Text(text), now) {
            PreparedLocal::Send(pending) => {
                let msg = pending.message().clone();
                Step {
                    sends: vec![msg],
                    pending: vec![pending],
                    ..Step::default()
                }
            }
            PreparedLocal::Skip => Step::default(),
            PreparedLocal::TooLarge(bytes) => {
                eprintln!("nightjar: clipboard sync: a copy of {bytes} bytes is too large to send");
                let toast = self.tell(
                    TOLD_LARGE,
                    tr("This copy is too large for clipboard sync. Send it with Send clipboard to PC."),
                );
                Step {
                    toast,
                    ..Step::default()
                }
            }
        }
    }

    /// Commits local clipboard frames after the session sends them so failed sends remain retryable.
    pub fn confirm_sent(&mut self, step: &mut Step) {
        for pending in step.pending.drain(..) {
            self.rules.confirm_local(&pending);
        }
    }

    /// A frame from the PC.
    pub fn received(&mut self, frame: Frame, now: Instant) -> Step {
        let refused = match self.rules.received(frame, now) {
            Received::Apply(ClipboardItem::Text(text)) => {
                if self.clipboard.holds_files_for_sync(self.rules.files_upload())
                    && !self.rules.files()
                {
                    eprintln!(
                        "nightjar: clipboard sync: kept the files copied here instead of the PC's text"
                    );
                    return Step::default();
                }
                self.rules
                    .record_content_hash(content_hash_text(&text), now);
                self.last_pixel_hash = None;
                self.staging = None;
                return match self.clipboard.set_text(&text) {
                    Ok(()) => {
                        self.last_change_count = self.clipboard.change_count();
                        Step::default()
                    }
                    Err(error) => {
                        eprintln!(
                            "nightjar: clipboard sync: could not put the PC's copy on the clipboard: {error}"
                        );
                        let toast = self.tell(
                            TOLD_WRITE,
                            tr("Clipboard sync could not put the PC’s copy on this device’s clipboard."),
                        );
                        Step {
                            toast,
                            ..Step::default()
                        }
                    }
                };
            }
            Received::Apply(ClipboardItem::Png(png)) => {
                let (prepared, pixel_hash) = match crate::clipboard::prepare_png_with_hash(&png) {
                    Ok(ready) => ready,
                    Err(error) => {
                        eprintln!(
                            "nightjar: clipboard sync: rejected inline PNG from PC: {error}"
                        );
                        let toast = self.tell(
                            TOLD_REFUSED,
                            tr("Clipboard sync could not use a copy from the PC."),
                        );
                        return Step {
                            toast,
                            ..Step::default()
                        };
                    }
                };
                self.rules.record_content_hash(pixel_hash, now);
                self.last_pixel_hash = Some(pixel_hash);
                self.staging = None;
                return match self.clipboard.write_prepared_png(prepared, &png) {
                    Ok(()) => {
                        self.last_change_count = self.clipboard.change_count();
                        Step::default()
                    }
                    Err(error) => {
                        eprintln!(
                            "nightjar: clipboard sync: could not put the PC's image on the clipboard: {error}"
                        );
                        let toast = self.tell(
                            TOLD_WRITE,
                            tr("Clipboard sync could not put the PC’s copy on this device’s clipboard."),
                        );
                        Step {
                            toast,
                            ..Step::default()
                        }
                    }
                };
            }
            Received::Apply(ClipboardItem::TextAndPng { text, png }) => {
                let (prepared, pixel_hash) = match crate::clipboard::prepare_png_with_hash(&png) {
                    Ok(ready) => ready,
                    Err(error) => {
                        eprintln!(
                            "nightjar: clipboard sync: rejected inline compound PNG from PC: {error}"
                        );
                        let toast = self.tell(
                            TOLD_REFUSED,
                            tr("Clipboard sync could not use a copy from the PC."),
                        );
                        return Step {
                            toast,
                            ..Step::default()
                        };
                    }
                };
                self.rules
                    .record_content_hash(content_hash_text(&text), now);
                self.rules.record_content_hash(pixel_hash, now);
                self.last_pixel_hash = Some(pixel_hash);
                self.staging = None;
                return match self
                    .clipboard
                    .write_text_and_prepared_png(&text, prepared, &png)
                {
                    Ok(()) => {
                        self.last_change_count = self.clipboard.change_count();
                        Step::default()
                    }
                    Err(error) => {
                        eprintln!(
                            "nightjar: clipboard sync: could not put the PC's text+image on the clipboard: {error}"
                        );
                        let toast = self.tell(
                            TOLD_WRITE,
                            tr("Clipboard sync could not put the PC’s copy on this device’s clipboard."),
                        );
                        Step {
                            toast,
                            ..Step::default()
                        }
                    }
                };
            }
            Received::Apply(ClipboardItem::BlobRef {
                reference,
                compound_text,
            }) => {
                return Step {
                    actions: vec![AsyncAction::DownloadBlob {
                        blob_ref: reference,
                        companion_text: compound_text,
                    }],
                    ..Step::default()
                };
            }
            Received::Apply(ClipboardItem::Files(offer)) => {
                return Step {
                    actions: vec![AsyncAction::DownloadFiles { offer }],
                    ..Step::default()
                };
            }
            Received::Apply(ClipboardItem::FileChunkRequest(req)) => {
                if let Some(offer) = self
                    .active_local_offer
                    .as_ref()
                    .filter(|o| o.offer.id == req.id)
                    && let Some(Some(path)) = offer.paths.get(req.index as usize)
                {
                    return Step {
                        actions: vec![AsyncAction::ServeFileChunk {
                            req,
                            path: path.clone(),
                        }],
                        ..Step::default()
                    };
                }
                eprintln!(
                    "nightjar: clipboard sync: rejecting file chunk request for unknown/superseded offer"
                );
                return Step {
                    actions: vec![AsyncAction::RejectFileChunk {
                        ticket: req.ticket,
                        reason: "offer_not_found".into(),
                    }],
                    ..Step::default()
                };
            }
            Received::Nothing => return Step::default(),
            Received::Refused(refused) => refused,
        };
        eprintln!(
            "nightjar: clipboard sync: refused the PC's copy: {}",
            refused.reason()
        );
        let toast = if refused == Refused::Images {
            self.tell(
                TOLD_IMAGE,
                tr("The PC copied an image. Clipboard sync carries text; use Copy PC image here."),
            )
        } else {
            self.tell(
                TOLD_REFUSED,
                tr("Clipboard sync could not use a copy from the PC."),
            )
        };
        Step {
            toast,
            ..Step::default()
        }
    }

    /// Handles the completion of an out-of-band HTTPS / staging worker task on the main thread.
    pub fn async_done(&mut self, done: AsyncDone, now: Instant) -> Step {
        match done {
            AsyncDone::BlobUploaded {
                blob_ref,
                companion_text,
                content_hash,
            } => {
                self.in_flight_upload_hash = None;
                let is_png_blob = blob_ref.mime == MIME_PNG;
                let item = ClipboardItem::BlobRef {
                    reference: blob_ref,
                    compound_text: None,
                };
                if let Some(text) = companion_text
                    && let Some((tp, ip)) =
                        self.rules.prepare_local_compound(text, item.clone(), now)
                {
                    if let Some(h) = content_hash {
                        self.rules.record_content_hash(h, now);
                        self.last_pixel_hash = Some(h);
                    }
                    let sends = vec![tp.message().clone(), ip.message().clone()];
                    return Step {
                        sends,
                        pending: vec![tp, ip],
                        ..Step::default()
                    };
                }
                match self.rules.prepare_local(item, now) {
                    PreparedLocal::Send(pending) => {
                        if let Some(h) = content_hash {
                            self.rules.record_content_hash(h, now);
                            if is_png_blob {
                                self.last_pixel_hash = Some(h);
                            }
                        }
                        let msg = pending.message().clone();
                        Step {
                            sends: vec![msg],
                            pending: vec![pending],
                            ..Step::default()
                        }
                    }
                    _ => Step::default(),
                }
            }
            AsyncDone::BlobDownloaded {
                mime,
                data,
                prepared,
                companion_text,
            } => {
                if mime == MIME_FILE_OFFER {
                    if let Some(offer) = FileOffer::decode_json(&data)
                        && self.rules.files_download()
                    {
                        return Step {
                            actions: vec![AsyncAction::DownloadFiles { offer }],
                            ..Step::default()
                        };
                    }
                    return Step::default();
                }
                if mime != MIME_PNG {
                    return Step::default();
                }
                let (prepared, pixel_hash) = match prepared {
                    Some(ready) => ready,
                    None => match crate::clipboard::prepare_png_with_hash(&data) {
                        Ok(ready) => ready,
                        Err(error) => {
                            eprintln!(
                                "nightjar: clipboard sync: rejected downloaded image: {error}"
                            );
                            return Step::default();
                        }
                    },
                };
                self.rules.record_content_hash(pixel_hash, now);
                self.last_pixel_hash = Some(pixel_hash);
                self.staging = None;
                let res = if let Some(text) = companion_text {
                    self.rules
                        .record_content_hash(content_hash_text(&text), now);
                    self.clipboard
                        .write_text_and_prepared_png(&text, prepared, &data)
                } else {
                    self.clipboard.write_prepared_png(prepared, &data)
                };
                if let Err(error) = res {
                    eprintln!(
                        "nightjar: clipboard sync: could not write downloaded image: {error}"
                    );
                } else {
                    self.last_change_count = self.clipboard.change_count();
                }
                Step::default()
            }
            AsyncDone::FilesDownloaded {
                staging,
                paths,
                offer_hash,
            } => {
                self.rules.record_content_hash(offer_hash, now);
                self.staging = Some(staging);
                if let Err(error) = self.clipboard.write_files(&paths) {
                    eprintln!(
                        "nightjar: clipboard sync: could not place downloaded files on clipboard: {error}"
                    );
                } else {
                    self.last_change_count = self.clipboard.change_count();
                }
                Step::default()
            }
            AsyncDone::ChunkServed => Step::default(),
            AsyncDone::Failed(error) => {
                self.in_flight_upload_hash = None;
                eprintln!("nightjar: clipboard sync async error: {error}");
                Step::default()
            }
        }
    }

    /// A `0x5508` message from the PC that was not a frame.
    pub fn rejected(&mut self, bytes: usize) -> Step {
        eprintln!(
            "nightjar: clipboard sync: dropped a {bytes}-byte message that is not a clipboard frame"
        );
        let toast = self.tell(
            TOLD_REFUSED,
            tr("Clipboard sync could not use a copy from the PC."),
        );
        Step {
            toast,
            ..Step::default()
        }
    }
}

/// Downloads all files in a host `FileOffer` into a new RAII `ClientStagingGuard`,
/// enforcing `validate_relative_path` and returning `(guard, top_level_paths)`.
pub fn download_offer_to_staging(
    client: &nightjar_core::http::HostClient,
    offer: &FileOffer,
) -> Result<(ClientStagingGuard, Vec<PathBuf>), String> {
    if !offer.validate() {
        return Err("invalid file offer".into());
    }
    let staging = ClientStagingGuard::create(&offer.id)?;
    for (index, entry) in offer.files.iter().enumerate() {
        if entry.dir {
            staging.create_dir(&entry.path)?;
        } else {
            let mut file = staging.create_file(&entry.path)?;
            let written = client
                .download_clipboard_file_to_writer(&offer.id, index, entry.size, &mut file)
                .map_err(|e| e.to_string())?;
            if written != entry.size {
                return Err(format!(
                    "downloaded size mismatch for {}: got {}, expected {}",
                    entry.path, written, entry.size
                ));
            }
        }
    }
    let top_paths = staging.top_level_paths(offer)?;
    Ok((staging, top_paths))
}

/// Reads a bounded byte range `[offset, offset + length)` from a local file for `KIND_FILE_CHUNK_REQ`.
pub fn read_file_chunk(
    path: &std::path::Path,
    offset: u64,
    length: u32,
) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let len = usize::try_from(length).map_err(|_| "chunk length overflow".to_owned())?;
    if len == 0 || len > rubylight_protocol::clipboard_sync::MAX_FILE_CHUNK_BYTES {
        return Err("chunk length out of bounds".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; len];
    let mut total = 0;
    while total < len {
        let n = file.read(&mut buf[total..]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        total += n;
    }
    buf.truncate(total);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clipboard_files::names_local_files;
    use rubylight_protocol::clipboard_sync::{
        KIND_FILE_CHUNK_REQ, KIND_FILES, KIND_PNG, KIND_REF, KIND_TEXT, MAX_PAYLOAD_BYTES,
    };

    #[derive(Default)]
    struct Fake {
        text: String,
        png: Option<Vec<u8>>,
        file_paths: Vec<PathBuf>,
        fail_read: bool,
        fail_write: bool,
        writes: u32,
        image_writes: u32,
        compound_writes: u32,
        file_writes: u32,
        files: bool,
        change_count: Option<i64>,
        reads: std::cell::Cell<u32>,
    }

    impl Clipboard for &mut Fake {
        fn holds_files(&self) -> bool {
            self.files || !self.file_paths.is_empty()
        }
        fn change_count(&self) -> Option<i64> {
            self.change_count
        }
        fn text(&self) -> Result<String, String> {
            self.reads.set(self.reads.get() + 1);
            if self.fail_read {
                Err("locked".into())
            } else {
                Ok(self.text.clone())
            }
        }
        fn set_text(&mut self, text: &str) -> Result<(), String> {
            if self.fail_write {
                return Err("locked".into());
            }
            self.writes += 1;
            self.text = text.into();
            if let Some(c) = &mut self.change_count {
                *c += 1;
            }
            Ok(())
        }
        fn read_png(&self) -> Result<Option<Vec<u8>>, String> {
            Ok(self.png.clone())
        }
        fn write_png(&mut self, png: &[u8]) -> Result<(), String> {
            if self.fail_write {
                return Err("locked".into());
            }
            self.image_writes += 1;
            self.png = Some(png.to_vec());
            Ok(())
        }
        fn write_text_and_png(&mut self, text: &str, png: &[u8]) -> Result<(), String> {
            if self.fail_write {
                return Err("locked".into());
            }
            self.compound_writes += 1;
            self.text = text.into();
            self.png = Some(png.to_vec());
            Ok(())
        }
        fn read_files(&self) -> Result<Vec<PathBuf>, String> {
            Ok(self.file_paths.clone())
        }
        fn write_files(&mut self, paths: &[PathBuf]) -> Result<(), String> {
            if self.fail_write {
                return Err("locked".into());
            }
            self.file_writes += 1;
            self.file_paths = paths.to_vec();
            Ok(())
        }
    }

    fn tiny_png(rgba: [u8; 4]) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(1, 1, image::Rgba(rgba));
        let mut out = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    fn sent_frame(sync: &mut Sync<&mut Fake>, now: Instant) -> Frame {
        let mut step = sync.changed(now);
        sync.confirm_sent(&mut step);
        assert_eq!(step.sends.len(), 1);
        match step.sends.into_iter().next() {
            Some(ClientMessage::ClipboardSync(frame)) => frame,
            other => panic!("{other:?}"),
        }
    }

    fn from_pc(token: u32, text: &str) -> Frame {
        Frame {
            kind: KIND_TEXT,
            token,
            payload: text.as_bytes().to_vec(),
        }
    }

    #[test]
    fn the_start_sends_a_hello_and_keeps_the_clipboard_here() {
        let mut fake = Fake {
            text: "before".into(),
            ..Fake::default()
        };
        let (mut sync, hello) = Sync::start(&mut fake);
        assert!(matches!(hello, ClientMessage::ClipboardSync(ref f) if f.is_hello()));
        let now = Instant::now();
        assert_eq!(sync.changed(now), Step::default());
        sync.clipboard.text = "copied".into();
        let sent = sent_frame(&mut sync, now);
        assert_eq!(
            (sent.kind, sent.payload.as_slice()),
            (KIND_TEXT, &b"copied"[..])
        );
    }

    #[test]
    fn failed_send_keeps_local_clipboard_retryable() {
        let mut fake = Fake::default();
        let (mut sync, _) = Sync::start(&mut fake);
        let now = Instant::now();
        sync.clipboard.text = "retry".into();
        let unsent = sync.changed(now);
        assert_eq!(unsent.sends.len(), 1);
        let mut retried = sync.changed(now);
        assert_eq!(retried.sends.len(), 1);
        sync.confirm_sent(&mut retried);
        assert_eq!(sync.changed(now), Step::default());
    }

    #[test]
    fn the_pcs_copy_lands_here_and_does_not_go_back() {
        let mut fake = Fake::default();
        let (mut sync, _) = Sync::start(&mut fake);
        let now = Instant::now();
        assert_eq!(
            sync.received(from_pc(7, "from the pc"), now),
            Step::default()
        );
        assert_eq!(
            (sync.clipboard.text.as_str(), sync.clipboard.writes),
            ("from the pc", 1)
        );
        assert_eq!(sync.changed(now), Step::default());
        sync.clipboard.text = "mine".into();
        let mine = sent_frame(&mut sync, now);
        sync.clipboard.text = "newer".into();
        sent_frame(&mut sync, now);
        assert_eq!(sync.received(mine, now), Step::default());
        assert_eq!(
            (sync.clipboard.text.as_str(), sync.clipboard.writes),
            ("newer", 1)
        );
    }

    #[test]
    fn files_copied_here_are_not_replaced_by_the_pcs_text_nor_sent_as_paths() {
        let mut fake = Fake {
            text: "/home/me/report.pdf".into(),
            files: true,
            ..Fake::default()
        };
        let (mut sync, _) = Sync::start(&mut fake);
        let now = Instant::now();
        assert_eq!(
            sync.received(from_pc(7, "from the pc"), now),
            Step::default()
        );
        assert_eq!(
            (sync.clipboard.text.as_str(), sync.clipboard.writes),
            ("/home/me/report.pdf", 0)
        );
        sync.clipboard.text = "/home/me/other.pdf".into();
        assert_eq!(sync.changed(now), Step::default());
        sync.clipboard.files = false;
        sync.clipboard.text = "words".into();
        sent_frame(&mut sync, now);
        assert_eq!(
            sync.received(from_pc(8, "the pc's words"), now),
            Step::default()
        );
        assert_eq!(
            (sync.clipboard.text.as_str(), sync.clipboard.writes),
            ("the pc's words", 1)
        );
    }

    #[test]
    fn only_file_addresses_count_as_files() {
        assert!(names_local_files(
            "file:///home/me/a.txt\r\nfile:///home/me/b.txt\r\n"
        ));
        assert!(names_local_files(
            "# a comment\nhttps://example.com/\nFILE:///tmp/x\n"
        ));
        assert!(!names_local_files("https://example.com/picture.png\n"));
        assert!(!names_local_files("# file:///commented\n"));
        assert!(!names_local_files(""));
    }

    #[test]
    fn trouble_is_said_once_per_kind() {
        let mut fake = Fake::default();
        let (mut sync, _) = Sync::start(&mut fake);
        let now = Instant::now();
        sync.clipboard.text = "x".repeat(MAX_PAYLOAD_BYTES + 1);
        let large = sync.changed(now);
        assert!(large.sends.is_empty() && large.toast.is_some());
        assert_eq!(sync.changed(now), Step::default());

        sync.clipboard.fail_write = true;
        assert!(sync.received(from_pc(1, "a"), now).toast.is_some());
        assert!(sync.received(from_pc(2, "b"), now).toast.is_none());

        let png = Frame {
            kind: KIND_PNG,
            token: 3,
            payload: vec![0x89],
        };
        assert!(sync.received(png.clone(), now).toast.is_some());
        assert!(sync.received(png, now).toast.is_none());

        assert!(sync.rejected(3).toast.is_some());
        assert!(
            sync.received(
                Frame {
                    kind: 9,
                    token: 4,
                    payload: vec![1]
                },
                now
            )
            .toast
            .is_none()
        );

        sync.clipboard.fail_read = true;
        assert!(sync.changed(now).toast.is_some());
        assert!(sync.changed(now).toast.is_none());
    }

    #[test]
    fn live_png_compound_burst_kind_ref_and_pixel_hash_echo_suppression() {
        let mut fake = Fake::default();
        let (mut sync, _) = Sync::start_with_caps(&mut fake, true, true, true);
        let now = Instant::now();
        let png = tiny_png([10, 20, 30, 255]);

        // 1. Outbound compound text + inline PNG shares one non-zero token.
        sync.clipboard.text = "caption".into();
        sync.clipboard.png = Some(png.clone());
        let mut step = sync.changed(now);
        sync.confirm_sent(&mut step);
        assert_eq!(step.sends.len(), 2);
        let (t1, t2) = match (&step.sends[0], &step.sends[1]) {
            (ClientMessage::ClipboardSync(f1), ClientMessage::ClipboardSync(f2)) => {
                assert_eq!(f1.kind, KIND_TEXT);
                assert_eq!(f2.kind, KIND_PNG);
                (f1.token, f2.token)
            }
            other => panic!("{other:?}"),
        };
        assert_ne!(t1, 0);
        assert_eq!(t1, t2);

        // 2. Inbound compound burst writes both atomically and suppresses re-encoded echo.
        let png2 = tiny_png([99, 88, 77, 255]);
        assert_eq!(
            sync.received(from_pc(55, "from host"), now),
            Step::default()
        );
        assert_eq!(
            sync.received(
                Frame {
                    kind: KIND_PNG,
                    token: 55,
                    payload: png2.clone()
                },
                now
            ),
            Step::default()
        );
        assert_eq!(sync.clipboard.compound_writes, 1);
        // Simulate OS re-encoding the exact same pixel image (different PNG bytes, same RGBA).
        let mut reencoded = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([99, 88, 77, 255]));
            let encoder = image::codecs::png::PngEncoder::new_with_quality(
                &mut reencoded,
                image::codecs::png::CompressionType::Fast,
                image::codecs::png::FilterType::NoFilter,
            );
            image::ImageEncoder::write_image(
                encoder,
                img.as_raw(),
                1,
                1,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        }
        sync.clipboard.text.clear();
        sync.clipboard.png = Some(reencoded);
        assert_eq!(sync.changed(now), Step::default());
        // Even well past the 5 s ECHO window, late OS notifications of the same received image
        // must not bounce back (`last_pixel_hash` persists until the clipboard actually changes).
        assert_eq!(
            sync.changed(now + std::time::Duration::from_secs(30)),
            Step::default()
        );

        // 3. Large PNG (> 60 KiB) triggers AsyncAction::UploadBlob -> AsyncDone::BlobUploaded -> KIND_REF.
        let mut large_png = png.clone();
        large_png.resize(INLINE_THRESHOLD_BYTES + 128, 0);
        sync.clipboard.png = Some(large_png);
        let upload_step = sync.changed(now);
        assert!(upload_step.sends.is_empty());
        assert!(matches!(
            upload_step.actions.as_slice(),
            [AsyncAction::UploadBlob { mime: MIME_PNG, .. }]
        ));
        let blob_ref = BlobRef {
            id: "0123456789abcdef0123456789abcdef".into(),
            mime: MIME_PNG.into(),
            size: (INLINE_THRESHOLD_BYTES + 128) as u64,
        };
        let mut ref_step = sync.async_done(
            AsyncDone::BlobUploaded {
                blob_ref,
                companion_text: None,
                content_hash: None,
            },
            now,
        );
        sync.confirm_sent(&mut ref_step);
        assert_eq!(ref_step.sends.len(), 1);
        assert!(matches!(
            ref_step.sends[0],
            ClientMessage::ClipboardSync(Frame { kind: KIND_REF, .. })
        ));
    }

    #[test]
    fn live_file_offer_and_chunk_request_round_trip() {
        let dir = std::env::temp_dir().join(format!("nj-clip-files-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fpath = dir.join("doc.txt");
        std::fs::write(&fpath, b"hello world").unwrap();

        let mut fake = Fake {
            file_paths: vec![fpath.clone()],
            ..Fake::default()
        };
        // Pre-existing baseline files must NOT be sent on an unchanged update even though
        // `LocalFileOffer::collect` generates a fresh random offer id each time.
        let (mut sync, _) = Sync::start_with_caps(&mut fake, true, true, true);
        let now = Instant::now();
        assert_eq!(sync.changed(now), Step::default());

        // Switching to a new file sends KIND_FILES.
        let fpath2 = dir.join("doc2.txt");
        std::fs::write(&fpath2, b"second file").unwrap();
        sync.clipboard.file_paths = vec![fpath2.clone()];
        let mut step = sync.changed(now);
        sync.confirm_sent(&mut step);
        assert_eq!(step.sends.len(), 1);
        let offer = match &step.sends[0] {
            ClientMessage::ClipboardSync(Frame {
                kind: KIND_FILES,
                payload,
                ..
            }) => FileOffer::decode_json(payload).unwrap(),
            other => panic!("{other:?}"),
        };
        assert_eq!(offer.files.len(), 1);
        assert_eq!(offer.files[0].path, "doc2.txt");

        // Host requests a chunk of index 0 -> AsyncAction::ServeFileChunk.
        let req = FileChunkRequest {
            id: offer.id.clone(),
            index: 0,
            offset: 0,
            length: 11,
            ticket: "abcdef0123456789abcdef0123456789".into(),
        };
        let chunk_step = sync.received(
            Frame {
                kind: KIND_FILE_CHUNK_REQ,
                token: 99,
                payload: req.encode_json().unwrap().into_bytes(),
            },
            now,
        );
        assert_eq!(
            chunk_step.actions,
            vec![AsyncAction::ServeFileChunk { req, path: fpath2 }]
        );

        // Request for an unknown/superseded offer must emit RejectFileChunk (not drop silently).
        let stale_req = FileChunkRequest {
            id: "00000000000000000000000000000000".into(),
            index: 0,
            offset: 0,
            length: 11,
            ticket: "fedcba9876543210fedcba9876543210".into(),
        };
        let reject_step = sync.received(
            Frame {
                kind: KIND_FILE_CHUNK_REQ,
                token: 100,
                payload: stale_req.encode_json().unwrap().into_bytes(),
            },
            now,
        );
        assert_eq!(
            reject_step.actions,
            vec![AsyncAction::RejectFileChunk {
                ticket: "fedcba9876543210fedcba9876543210".into(),
                reason: "offer_not_found".into(),
            }]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inline_png_enforces_png_size_limits_and_same_offer_staging_replacement_keeps_new_files() {
        let mut fake = Fake::default();
        let (mut sync, _) = Sync::start_with_caps(&mut fake, true, true, true);
        let now = Instant::now();

        // Inline PNG claiming 20000x20000 dimensions must be refused before decoding/writing.
        let mut bomb = nightjar_core::http::PNG_SIGNATURE.to_vec();
        bomb.extend_from_slice(b"\0\0\0\x0dIHDR");
        bomb.extend_from_slice(&20_000u32.to_be_bytes());
        bomb.extend_from_slice(&20_000u32.to_be_bytes());
        bomb.extend_from_slice(&[8, 6, 0, 0, 0]);
        let refused = sync.received(
            Frame {
                kind: KIND_PNG,
                token: 77,
                payload: bomb,
            },
            now,
        );
        assert!(refused.toast.is_some());
        assert_eq!(sync.clipboard.image_writes, 0);

        // Re-receiving the same offer_id must NOT delete freshly downloaded files on Drop.
        let offer_id = "0123456789abcdef0123456789abcdef";
        let staging1 = ClientStagingGuard::create(offer_id).unwrap();
        let file1 = staging1.safe_join("a.txt").unwrap();
        {
            use std::io::Write;
            staging1.create_file("a.txt").unwrap().write_all(b"v1").unwrap();
        }
        sync.async_done(
            AsyncDone::FilesDownloaded {
                staging: staging1,
                paths: vec![file1.clone()],
                offer_hash: 1,
            },
            now,
        );
        assert!(file1.exists());

        let staging2 = ClientStagingGuard::create(offer_id).unwrap();
        let file2 = staging2.safe_join("a.txt").unwrap();
        {
            use std::io::Write;
            staging2.create_file("a.txt").unwrap().write_all(b"v2").unwrap();
        }
        sync.async_done(
            AsyncDone::FilesDownloaded {
                staging: staging2,
                paths: vec![file2.clone()],
                offer_hash: 2,
            },
            now,
        );
        assert!(!file1.exists(), "old staging dir should be cleaned up");
        assert!(file2.exists(), "new staging dir must remain intact");
        assert_eq!(std::fs::read(&file2).unwrap(), b"v2");
    }

    #[test]
    fn change_count_skips_unchanged_reads_and_ignores_own_writes() {
        let mut fake = Fake {
            text: "initial".into(),
            change_count: Some(10),
            ..Fake::default()
        };
        let (mut sync, _) = Sync::start_with_caps(&mut fake, true, false, false);
        let initial_reads = sync.clipboard.reads.get();
        let now = Instant::now();

        // Unchanged changeCount must NOT touch `text()` (no iOS 16+ paste alert).
        assert_eq!(sync.changed(now), Step::default());
        assert_eq!(sync.clipboard.reads.get(), initial_reads);

        // Receiving text from host updates changeCount to 11; subsequent changed() must skip reading.
        assert_eq!(sync.received(from_pc(1, "from host"), now), Step::default());
        assert_eq!(sync.clipboard.change_count, Some(11));
        assert_eq!(sync.changed(now), Step::default());
        assert_eq!(sync.clipboard.reads.get(), initial_reads);

        // External local copy increments changeCount to 12 -> reads and sends once.
        sync.clipboard.text = "local copy".into();
        sync.clipboard.change_count = Some(12);
        let sent = sent_frame(&mut sync, now);
        assert_eq!(sent.payload, b"local copy");
        assert_eq!(sync.clipboard.reads.get(), initial_reads + 1);
        assert_eq!(sync.changed(now), Step::default());
        assert_eq!(sync.clipboard.reads.get(), initial_reads + 1);
    }

    #[test]
    fn holds_files_for_sync_passes_files_upload_capability_flag() {
        struct ProbeFlagRecorder {
            seen: std::cell::RefCell<Vec<bool>>,
            text: String,
        }
        impl Clipboard for &ProbeFlagRecorder {
            fn text(&self) -> Result<String, String> {
                Ok(self.text.clone())
            }
            fn set_text(&mut self, _text: &str) -> Result<(), String> {
                Ok(())
            }
            fn holds_files(&self) -> bool {
                false
            }
            fn holds_files_for_sync(&self, files_upload: bool) -> bool {
                self.seen.borrow_mut().push(files_upload);
                false
            }
        }

        let rec = ProbeFlagRecorder {
            seen: std::cell::RefCell::new(Vec::new()),
            text: String::new(),
        };
        let (mut sync_off, _) = Sync::start_with_caps(&rec, false, false, false);
        let _ = sync_off.changed(Instant::now());
        assert_eq!(*rec.seen.borrow(), vec![false]);

        rec.seen.borrow_mut().clear();
        let (mut sync_on, _) = Sync::start_with_caps(&rec, false, true, false);
        let _ = sync_on.changed(Instant::now());
        assert_eq!(*rec.seen.borrow(), vec![true]);
    }
}
