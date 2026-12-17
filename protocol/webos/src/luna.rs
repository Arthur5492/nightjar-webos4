//! The TV's system bus for the Bluetooth service (`crate::bluetooth`), through the `libhelpers` every
//! webOS TV carries for native apps: it runs the bus on a thread of its own under this app's name.

use std::ffi::{CStr, CString, c_char, c_int, c_ulong, c_void};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use libloading::Library;
use serde_json::Value;

use crate::bluetooth::Bus;

const LIBRARY: &str = "libhelpers.so.2";
const BLUETOOTH: &str = "luna://com.webos.service.bluetooth2";

type Callback = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> bool;

/// `HContext` of webosbrew's `libhelpers.h`. The library keeps the pointer until the last reply.
#[repr(C)]
struct Context {
    callback: Callback,
    replies: *const Sender<String>,
    unknown: *mut c_void,
    multiple: c_int,
    public: c_int,
    token: c_ulong,
    /// The header's size is worked out, not published: room for fields it does not know.
    spare: [usize; 24],
}

pub struct Luna {
    _library: Library,
    call: unsafe extern "C" fn(*const c_char, *const c_char, *mut Context) -> c_int,
    cancel: unsafe extern "C" fn(*mut Context) -> c_int,
    /// One request is handed over at a time: the first one starts the library's thread.
    handing: Mutex<()>,
}

/// `HLunaServiceMessage`, for the callback, which is given no room for it.
static MESSAGE: Mutex<Option<unsafe extern "C" fn(*mut c_void) -> *const c_char>> = Mutex::new(None);

/// Runs on the library's thread. The reply goes out last: the context may be gone after it.
unsafe extern "C" fn replied(_bus: *mut c_void, message: *mut c_void, context: *mut c_void) -> bool {
    let Some(read) = *MESSAGE.lock().unwrap_or_else(PoisonError::into_inner) else { return true };
    // SAFETY: the library passes back the context it was given, alive until its reply is sent, and
    // a message whose text lives as long as this call.
    let (replies, text) = unsafe {
        let replies = (*(*context.cast::<Context>()).replies).clone();
        let text = read(message);
        (replies, if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() })
    };
    let _ = replies.send(text);
    true
}

/// A request that was handed over, and where its replies come.
struct Request {
    context: *mut Context,
    replies: Receiver<String>,
}

impl Request {
    fn reply(&self, wait: Duration) -> Result<Value, String> {
        let text = self.replies.recv_timeout(wait).map_err(|e| match e {
            RecvTimeoutError::Timeout => "the TV did not answer".to_owned(),
            RecvTimeoutError::Disconnected => "the TV's bus closed".to_owned(),
        })?;
        serde_json::from_str(&text).map_err(|e| format!("the TV's answer is not JSON: {e}"))
    }
}

impl Luna {
    pub fn open() -> Result<Self, String> {
        // SAFETY: opening the library runs no code beyond its initialisers; the signatures are
        // `libhelpers.h`'s.
        unsafe {
            let library = Library::new(LIBRARY).map_err(|e| e.to_string())?;
            let call = *library.get(b"HLunaServiceCall\0").map_err(|e| e.to_string())?;
            let cancel = *library.get(b"HUnregisterServiceCallback\0").map_err(|e| e.to_string())?;
            let message = *library.get(b"HLunaServiceMessage\0").map_err(|e| e.to_string())?;
            *MESSAGE.lock().unwrap_or_else(PoisonError::into_inner) = Some(message);
            Ok(Self { _library: library, call, cancel, handing: Mutex::new(()) })
        }
    }

    fn request(&self, method: &str, request: &Value, multiple: bool) -> Result<Request, String> {
        let uri = CString::new(format!("{BLUETOOTH}{method}")).map_err(|e| e.to_string())?;
        let payload = CString::new(request.to_string()).map_err(|e| e.to_string())?;
        let (sender, replies) = channel();
        let context = Box::into_raw(Box::new(Context {
            callback: replied,
            replies: Box::into_raw(Box::new(sender)),
            unknown: std::ptr::null_mut(),
            multiple: multiple.into(),
            public: 1,
            token: 0,
            spare: [0; 24],
        }));
        let _handing = self.handing.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: both texts outlive the call, and the context stays until `finish`.
        if unsafe { (self.call)(uri.as_ptr(), payload.as_ptr(), context) } != 0 {
            return Err("the TV's bus did not take the request".into());
        }
        Ok(Request { context, replies })
    }
}

impl Bus for Luna {
    fn call(&self, method: &str, request: Value, wait: Duration) -> Result<Value, String> {
        let request = self.request(method, &request, false)?;
        let reply = request.reply(wait)?;
        // SAFETY: its only reply came, so the library is done with it. After none, or a request
        // that was not taken, it may still be written to and is left alone.
        unsafe {
            let context = Box::from_raw(request.context);
            drop(Box::from_raw(context.replies.cast_mut()));
        }
        Ok(reply)
    }

    fn follow(&self, method: &str, request: Value, wait: Duration, each: &mut dyn FnMut(Value) -> Result<bool, String>) -> Result<(), String> {
        let until = Instant::now() + wait;
        let request = self.request(method, &request, true)?;
        let done = loop {
            match request.reply(until.saturating_duration_since(Instant::now())).and_then(&mut *each) {
                Ok(false) => {}
                Ok(true) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        // SAFETY: the context is the library's own from `request`. One more reply may be on its way
        // on the library's thread, so a subscription's few bytes are never freed.
        unsafe { (self.cancel)(request.context) };
        done
    }

    fn log(&self, line: &str) {
        crate::log::line(line);
    }
}
