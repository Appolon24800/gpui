//! The frozen seam between the Android host and the GPUI backend.
//!
//! Every lane builds against these signatures. Positions and sizes are physical pixels unless a
//! field says otherwise, and text offsets are UTF-16 code units, as on Android.

use std::{
    ffi::c_void,
    fmt,
    ops::Range,
    ptr::NonNull,
    sync::{Arc, Mutex, PoisonError, mpsc},
    time::Duration,
};

use futures::channel::oneshot;
use gpui::ThermalState;
pub use gpui::{A11yCallbacks, AppLifecyclePhase, TextInputConfiguration};
use raw_window_handle::{
    AndroidNdkWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle,
    RawWindowHandle, WindowHandle,
};

/// The host installed in this process, until the platform takes its events.
static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);

/// Called after an event is queued, to wake the loop that drains it.
type Waker = Arc<dyn Fn() + Send + Sync>;

/// The installed port, and the event stream until `Platform::run` claims it.
struct Installed {
    port: Arc<dyn HostPort>,
    events: Option<HostEvents>,
}

/// Hands the backend its host. Call once, before `gpui_platform::application()`.
///
/// # Panics
///
/// Panics on a second call, because a process has exactly one host.
pub fn install(port: Arc<dyn HostPort>, events: HostEvents) {
    let mut installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(
        installed.is_none(),
        "gpui_android::install was called twice"
    );
    *installed = Some(Installed {
        port,
        events: Some(events),
    });
}

/// Creates the queue that carries host events to `gpui-main`.
pub fn channel() -> (HostSender, HostEvents) {
    let (queue, receiver) = mpsc::channel();
    let waker = Arc::new(Mutex::new(None));
    (
        HostSender {
            queue,
            waker: waker.clone(),
        },
        HostEvents {
            queue: receiver,
            waker,
        },
    )
}

/// The installed host's port, if [`install`] has run.
pub(crate) fn installed_port() -> Option<Arc<dyn HostPort>> {
    let installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);
    installed.as_ref().map(|installed| installed.port.clone())
}

/// Takes the installed event stream. Only the first caller gets it.
pub(crate) fn take_installed_events() -> Option<HostEvents> {
    let mut installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);
    installed.as_mut()?.events.take()
}

/// What the backend asks of the operating system. Implemented by the host.
pub trait HostPort: Send + Sync + 'static {
    /// Sends a command without waiting for it to run.
    fn send(&self, command: HostCommand);
    /// Asks a question. A dropped sender means the host could not answer.
    fn ask(&self, question: HostQuestion) -> oneshot::Receiver<HostAnswer>;
    /// The screen reader bridge, if this host has one.
    fn a11y(&self) -> Option<Arc<dyn A11yBridge>>;
}

/// Connects GPUI's accessibility tree to the platform screen reader.
pub trait A11yBridge: Send + Sync + 'static {
    /// Starts the adapter with GPUI's activation, action and deactivation callbacks.
    fn init(&self, callbacks: A11yCallbacks);
    /// Applies a tree update.
    fn update(&self, tree: accesskit::TreeUpdate);
    /// Tells the adapter the window's bounds changed.
    fn bounds_changed(&self);
}

/// Something the host reports to the backend.
#[derive(Debug)]
pub enum HostEvent {
    /// The Activity moved to a new lifecycle phase.
    Lifecycle(AppLifecyclePhase),
    /// A drawable surface exists. The backend owns this reference until it drops it.
    SurfaceCreated(NativeSurface),
    /// The surface changed size or density.
    SurfaceChanged {
        /// Width in physical pixels.
        width: u32,
        /// Height in physical pixels.
        height: u32,
        /// Physical pixels per logical pixel.
        scale: f32,
    },
    /// The host blocks until `SurfaceAck` is dropped or completed.
    SurfaceDestroyed(SurfaceAck),
    /// Pointer input.
    Motion(MotionBatch),
    /// A hardware key.
    Key(HostKey),
    /// An edit from the soft keyboard.
    Ime(ImeEdit),
    /// The system bars, cutout or keyboard moved.
    Insets(HostInsets),
    /// The system back action.
    Back,
    /// The device configuration changed.
    Configuration(HostConfiguration),
    /// Android's `onTrimMemory` level.
    TrimMemory(u32),
    /// The device's thermal status changed.
    Thermal(HostThermal),
    /// The app was asked to open these URLs.
    OpenUrls(Vec<String>),
}

/// Something the backend tells the host to do.
#[derive(Clone, PartialEq, Eq)]
pub enum HostCommand {
    /// Whether the app handles the system back action right now.
    SetBackEnabled(bool),
    /// Shows the soft keyboard.
    ShowKeyboard,
    /// Hides the soft keyboard.
    HideKeyboard,
    /// Sets the focused field's keyboard options.
    ConfigureIme(TextInputConfiguration),
    /// Publishes the focused field's text, which the host caches for `InputConnection` reads.
    ImeState(ImeSnapshot),
    /// Opens a URL outside the app.
    OpenUrl(String),
    /// Replaces the clipboard's text.
    WriteClipboard(String),
    /// Keeps the display awake while true.
    KeepScreenOn(bool),
    /// Ends the app.
    Quit,
}

/// Something only the host can answer, asynchronously.
#[derive(Clone, PartialEq, Eq)]
pub enum HostQuestion {
    /// Answered with [`HostAnswer::Clipboard`].
    ReadClipboard,
    /// Answered with [`HostAnswer::Picked`].
    PickFiles(PickOptions),
    /// Answered with [`HostAnswer::Picked`].
    PickFolder(PickOptions),
    /// Answered with [`HostAnswer::Credential`].
    ReadCredential {
        /// The key the credential is stored under.
        url: String,
    },
    /// Answered with [`HostAnswer::Done`].
    WriteCredential {
        /// The key to store the credential under.
        url: String,
        /// The account name.
        user: String,
        /// The secret, which the host must encrypt at rest.
        secret: Vec<u8>,
    },
    /// Answered with [`HostAnswer::Done`].
    DeleteCredential {
        /// The key the credential is stored under.
        url: String,
    },
}

/// The host's reply to a [`HostQuestion`].
#[derive(Clone, PartialEq, Eq)]
pub enum HostAnswer {
    /// The clipboard's text, if it has any.
    Clipboard(Option<String>),
    /// The chosen URIs, or `None` when the user cancelled.
    Picked(Option<Vec<String>>),
    /// The stored user and secret, or `None` when nothing is stored under that key.
    Credential(Option<(String, Vec<u8>)>),
    /// The request succeeded and returns nothing.
    Done,
    /// The request failed, with a message for logs.
    Failed(String),
}

/// One owned reference to an `ANativeWindow`, released on drop.
pub struct NativeSurface {
    window: NonNull<c_void>,
    #[cfg(feature = "fake-host")]
    on_release: Option<Box<dyn FnOnce() + Send>>,
}

// SAFETY: `ANativeWindow` is reference counted and its functions may be called from any thread.
// The fake's release callback is only reached through `&mut self` in `drop`.
unsafe impl Send for NativeSurface {}
// SAFETY: as above, and shared references only read the pointer.
unsafe impl Sync for NativeSurface {}

impl NativeSurface {
    /// Takes over a reference the caller already owns, such as the result of
    /// `ANativeWindow_fromSurface`.
    ///
    /// # Safety
    ///
    /// `window` must be a live `ANativeWindow` and the caller must give up one reference to it.
    #[cfg(target_os = "android")]
    pub unsafe fn from_owned(window: NonNull<c_void>) -> Self {
        Self {
            window,
            #[cfg(feature = "fake-host")]
            on_release: None,
        }
    }

    /// Acquires a new reference to a window the caller keeps its own reference to.
    ///
    /// # Safety
    ///
    /// `window` must be a live `ANativeWindow`.
    #[cfg(target_os = "android")]
    pub unsafe fn from_borrowed(window: NonNull<c_void>) -> Self {
        // SAFETY: the caller guarantees the window is live.
        unsafe { ndk_sys::ANativeWindow_acquire(window.as_ptr().cast()) };
        // SAFETY: the reference acquired above is handed to the new value.
        unsafe { Self::from_owned(window) }
    }

    /// A surface with no real window, which runs `on_release` when dropped.
    ///
    /// Its pointer is dangling, so it must never reach a real graphics API.
    #[cfg(feature = "fake-host")]
    pub fn fake(on_release: impl FnOnce() + Send + 'static) -> Self {
        Self {
            window: NonNull::dangling(),
            on_release: Some(Box::new(on_release)),
        }
    }

    /// The raw `ANativeWindow`, valid for as long as this value lives.
    pub fn as_ptr(&self) -> *mut c_void {
        self.window.as_ptr()
    }
}

impl Drop for NativeSurface {
    fn drop(&mut self) {
        #[cfg(feature = "fake-host")]
        if let Some(on_release) = self.on_release.take() {
            on_release();
            return;
        }
        // SAFETY: this value owns one reference, and drop runs once.
        #[cfg(target_os = "android")]
        unsafe {
            ndk_sys::ANativeWindow_release(self.window.as_ptr().cast())
        };
    }
}

impl fmt::Debug for NativeSurface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("NativeSurface").field(&self.window).finish()
    }
}

impl HasWindowHandle for NativeSurface {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let handle = AndroidNdkWindowHandle::new(self.window);
        // SAFETY: this value keeps the window alive for the returned borrow.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::AndroidNdk(handle)) })
    }
}

impl HasDisplayHandle for NativeSurface {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::android())
    }
}

/// Tells the host the renderer has let go of a destroyed surface.
///
/// Completing it or dropping it unblocks the host, so a backend that fails cannot hang Android's
/// UI thread. Release the surface before either.
#[derive(Debug)]
pub struct SurfaceAck {
    done: mpsc::SyncSender<()>,
}

impl SurfaceAck {
    /// Creates an ack and the handle the host blocks on.
    pub fn pair() -> (Self, SurfaceAckWait) {
        let (done, wait) = mpsc::sync_channel(1);
        (Self { done }, SurfaceAckWait { wait })
    }

    /// Reports that the surface was released.
    pub fn complete(self) {
        self.done.send(()).ok();
    }
}

/// How a [`SurfaceAck`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceRelease {
    /// The renderer released the surface and completed the ack.
    Completed,
    /// The ack was dropped without being completed.
    Dropped,
}

/// The host's side of a [`SurfaceAck`].
#[derive(Debug)]
pub struct SurfaceAckWait {
    wait: mpsc::Receiver<()>,
}

impl SurfaceAckWait {
    /// Blocks until the ack is completed or dropped.
    pub fn wait(&self) -> SurfaceRelease {
        match self.wait.recv() {
            Ok(()) => SurfaceRelease::Completed,
            Err(_) => SurfaceRelease::Dropped,
        }
    }

    /// Blocks for at most `timeout`, returning `None` if the ack is still outstanding.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<SurfaceRelease> {
        match self.wait.recv_timeout(timeout) {
            Ok(()) => Some(SurfaceRelease::Completed),
            Err(mpsc::RecvTimeoutError::Disconnected) => Some(SurfaceRelease::Dropped),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
        }
    }
}

/// The host's end of the event queue. Cheap to clone and usable from any thread.
#[derive(Clone)]
pub struct HostSender {
    queue: mpsc::Sender<HostEvent>,
    waker: Arc<Mutex<Option<Waker>>>,
}

impl HostSender {
    /// Queues an event and wakes `gpui-main`. Never blocks on it.
    ///
    /// Returns false when the backend is gone. The event is then dropped, which also unblocks a
    /// host waiting on a [`SurfaceAck`] inside it.
    pub fn send(&self, event: HostEvent) -> bool {
        if self.queue.send(event).is_err() {
            return false;
        }
        let waker = self
            .waker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(waker) = waker {
            waker();
        }
        true
    }
}

impl fmt::Debug for HostSender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostSender").finish_non_exhaustive()
    }
}

/// The backend's end of the event queue, drained on `gpui-main`.
pub struct HostEvents {
    queue: mpsc::Receiver<HostEvent>,
    waker: Arc<Mutex<Option<Waker>>>,
}

impl HostEvents {
    /// Sets what runs after each queued event. It runs once now for events already waiting.
    pub fn set_waker(&self, waker: impl Fn() + Send + Sync + 'static) {
        let waker: Waker = Arc::new(waker);
        *self.waker.lock().unwrap_or_else(PoisonError::into_inner) = Some(waker.clone());
        waker();
    }

    /// The next event, if one is waiting.
    pub fn try_recv(&self) -> Option<HostEvent> {
        self.queue.try_recv().ok()
    }

    /// The next event, waiting at most `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<HostEvent> {
        self.queue.recv_timeout(timeout).ok()
    }
}

impl fmt::Debug for HostEvents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostEvents").finish_non_exhaustive()
    }
}

/// One `MotionEvent`, with its pointers and batched history.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionBatch {
    /// What happened.
    pub action: MotionAction,
    /// Index into `pointers` of the pointer `action` applies to.
    pub action_index: usize,
    /// The kind of device that produced the event.
    pub source: MotionSource,
    /// Android's input device id.
    pub device_id: i32,
    /// Every pointer's current state.
    pub pointers: Vec<MotionPointer>,
    /// Batched samples, oldest first, all older than `pointers`.
    pub history: Vec<MotionHistory>,
    /// Android's `AMOTION_EVENT_BUTTON_*` bits.
    pub buttons: u32,
    /// Android's `AMETA_*` bits.
    pub meta_state: u32,
    /// Horizontal and vertical scroll for [`MotionAction::Scroll`], in Android's axis units.
    pub scroll: (f32, f32),
    /// True when the system cancelled this pointer, as with palm rejection.
    pub canceled: bool,
    /// When the gesture began, in `SystemClock.uptimeNanos`.
    pub down_time_nanos: i64,
    /// When this event happened, in `SystemClock.uptimeNanos`.
    pub time_nanos: i64,
}

/// The action of a [`MotionBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionAction {
    /// The first pointer went down.
    Down,
    /// The last pointer went up.
    Up,
    /// Pointers moved.
    Move,
    /// The gesture was abandoned.
    Cancel,
    /// Another pointer went down.
    PointerDown,
    /// A pointer other than the last went up.
    PointerUp,
    /// A hovering pointer entered the view.
    HoverEnter,
    /// A hovering pointer moved.
    HoverMove,
    /// A hovering pointer left the view.
    HoverExit,
    /// A scroll wheel or trackpad scrolled.
    Scroll,
    /// A mouse or stylus button was pressed.
    ButtonPress,
    /// A mouse or stylus button was released.
    ButtonRelease,
}

/// The device class of a [`MotionBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionSource {
    /// A touchscreen.
    Touchscreen,
    /// A mouse.
    Mouse,
    /// A stylus.
    Stylus,
    /// A touchpad.
    Touchpad,
    /// Anything else.
    Other,
}

/// What a pointer physically is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionTool {
    /// Android did not say.
    Unknown,
    /// A finger.
    Finger,
    /// A stylus tip.
    Stylus,
    /// A mouse.
    Mouse,
    /// A stylus eraser.
    Eraser,
}

/// One pointer's current state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionPointer {
    /// Android's pointer id. It can be reused after the pointer lifts.
    pub id: i32,
    /// What the pointer physically is.
    pub tool: MotionTool,
    /// Horizontal position in the surface.
    pub x: f32,
    /// Vertical position in the surface.
    pub y: f32,
    /// Normalized pressure.
    pub pressure: f32,
}

/// A batched earlier sample of a [`MotionBatch`].
#[derive(Clone, Debug, PartialEq)]
pub struct MotionHistory {
    /// When this sample happened, in `SystemClock.uptimeNanos`.
    pub time_nanos: i64,
    /// Each pointer's position, in the same order as [`MotionBatch::pointers`].
    pub positions: Vec<(f32, f32)>,
}

/// A hardware key event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostKey {
    /// Whether the key went down or up.
    pub action: HostKeyAction,
    /// Android's `AKEYCODE_*`.
    pub key_code: i32,
    /// The hardware scan code.
    pub scan_code: i32,
    /// Android's `AMETA_*` bits.
    pub meta_state: u32,
    /// How many times this key has auto-repeated.
    pub repeat: u32,
    /// The character this key produces with `meta_state`, if any.
    pub unicode: Option<char>,
    /// Android's input device id.
    pub device_id: i32,
    /// When this event happened, in `SystemClock.uptimeNanos`.
    pub time_nanos: i64,
}

/// The direction of a [`HostKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostKeyAction {
    /// The key went down or repeated.
    Down,
    /// The key went up.
    Up,
}

/// An edit from the soft keyboard.
#[derive(Clone, PartialEq, Eq)]
pub struct ImeEdit {
    /// The [`ImeSnapshot::serial`] the keyboard saw when it made this edit.
    pub base_serial: u64,
    /// What it changed.
    pub change: ImeChange,
}

/// The `InputConnection` calls a keyboard can make. Offsets are UTF-16 code units.
#[derive(Clone, PartialEq, Eq)]
pub enum ImeChange {
    /// `commitText`.
    Commit {
        /// The text to insert.
        text: String,
        /// Android's `newCursorPosition`.
        new_cursor: i32,
    },
    /// `setComposingText`.
    Compose {
        /// The composing text.
        text: String,
        /// Android's `newCursorPosition`.
        new_cursor: i32,
    },
    /// `setComposingRegion`.
    SetComposingRegion {
        /// Region start.
        start: u32,
        /// Region end.
        end: u32,
    },
    /// `finishComposingText`.
    FinishComposing,
    /// `deleteSurroundingText`.
    DeleteSurrounding {
        /// Code units to delete before the selection.
        before: u32,
        /// Code units to delete after the selection.
        after: u32,
    },
    /// `deleteSurroundingTextInCodePoints`.
    DeleteSurroundingCodePoints {
        /// Code points to delete before the selection.
        before: u32,
        /// Code points to delete after the selection.
        after: u32,
    },
    /// `setSelection`.
    SetSelection {
        /// Selection start.
        start: u32,
        /// Selection end.
        end: u32,
    },
    /// `performEditorAction`.
    Action(ImeAction),
    /// `performContextMenuAction`.
    Menu(ImeMenuAction),
    /// `beginBatchEdit`.
    BeginBatch,
    /// `endBatchEdit`.
    EndBatch,
}

/// The keyboard's confirm key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImeAction {
    /// No specific action.
    Unspecified,
    /// Done.
    Done,
    /// Go.
    Go,
    /// Next field.
    Next,
    /// Previous field.
    Previous,
    /// Search.
    Search,
    /// Send.
    Send,
}

/// A keyboard context menu action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImeMenuAction {
    /// Select all.
    SelectAll,
    /// Cut.
    Cut,
    /// Copy.
    Copy,
    /// Paste.
    Paste,
    /// Paste without formatting.
    PasteAsPlainText,
}

/// The focused field as the keyboard should see it. Offsets are UTF-16 code units.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ImeSnapshot {
    /// Increases with every snapshot, so a stale keyboard edit can be recognized.
    pub serial: u64,
    /// The published part of the document.
    pub text: String,
    /// Where `text` starts in the document.
    pub text_start: u32,
    /// The whole document's length.
    pub document_len: u32,
    /// The selection, in document offsets.
    pub selection: Range<u32>,
    /// The composing region, in document offsets.
    pub composing: Option<Range<u32>>,
}

/// Regions the system covers, in physical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostEdges {
    /// Top edge.
    pub top: f32,
    /// Right edge.
    pub right: f32,
    /// Bottom edge.
    pub bottom: f32,
    /// Left edge.
    pub left: f32,
}

/// The window's current insets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostInsets {
    /// System bars and display cutout.
    pub safe_area: HostEdges,
    /// The soft keyboard.
    pub ime: HostEdges,
    /// Edges where the system claims swipes, such as gesture navigation.
    pub system_gestures: HostEdges,
    /// True during an inset animation, false once the values are at rest.
    pub animating: bool,
}

/// The device configuration the UI depends on.
#[derive(Clone, Debug, PartialEq)]
pub struct HostConfiguration {
    /// Night mode.
    pub dark: bool,
    /// Physical pixels per logical pixel.
    pub density: f32,
    /// The user's font scale.
    pub font_scale: f32,
    /// Available width in density-independent pixels.
    pub screen_width_dp: u32,
    /// Available height in density-independent pixels.
    pub screen_height_dp: u32,
    /// Android's `smallestScreenWidthDp`.
    pub smallest_width_dp: u32,
    /// The current orientation.
    pub orientation: HostOrientation,
    /// The primary locale as a BCP 47 tag.
    pub locale: String,
    /// Android's display id.
    pub display_id: u64,
    /// The display's width in physical pixels.
    pub display_width: u32,
    /// The display's height in physical pixels.
    pub display_height: u32,
    /// The display's refresh rate in hertz.
    pub refresh_rate: f32,
    /// True when the user turned off animations.
    pub reduce_motion: bool,
}

/// The device's orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostOrientation {
    /// Taller than wide.
    #[default]
    Portrait,
    /// Wider than tall.
    Landscape,
}

/// Android's `PowerManager` thermal status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostThermal {
    /// No throttling.
    #[default]
    None,
    /// Light throttling with no visible effect.
    Light,
    /// Moderate throttling with little visible effect.
    Moderate,
    /// Severe throttling the user can notice.
    Severe,
    /// The platform is reducing power as far as it can.
    Critical,
    /// Key components are shutting down.
    Emergency,
    /// The device is about to shut down.
    Shutdown,
}

impl From<HostThermal> for ThermalState {
    fn from(thermal: HostThermal) -> Self {
        match thermal {
            HostThermal::None => Self::Nominal,
            HostThermal::Light | HostThermal::Moderate => Self::Fair,
            HostThermal::Severe => Self::Serious,
            HostThermal::Critical | HostThermal::Emergency | HostThermal::Shutdown => {
                Self::Critical
            }
        }
    }
}

/// Options for the system file and folder pickers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PickOptions {
    /// MIME types to offer. Empty means any.
    pub mime_types: Vec<String>,
    /// Whether several items may be chosen.
    pub multiple: bool,
    /// A title for pickers that show one.
    pub title: Option<String>,
    /// A URI to start browsing from.
    pub start_uri: Option<String>,
}

// The types below can carry passwords or typed text, so their `Debug` output leaves it out and
// they stay safe to log.

impl fmt::Debug for HostCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SetBackEnabled(enabled) => {
                f.debug_tuple("SetBackEnabled").field(enabled).finish()
            }
            Self::ShowKeyboard => f.write_str("ShowKeyboard"),
            Self::HideKeyboard => f.write_str("HideKeyboard"),
            Self::ConfigureIme(configuration) => {
                f.debug_tuple("ConfigureIme").field(configuration).finish()
            }
            Self::ImeState(snapshot) => f.debug_tuple("ImeState").field(snapshot).finish(),
            Self::OpenUrl(url) => f.debug_tuple("OpenUrl").field(url).finish(),
            Self::WriteClipboard(_) => f.write_str("WriteClipboard(<redacted>)"),
            Self::KeepScreenOn(on) => f.debug_tuple("KeepScreenOn").field(on).finish(),
            Self::Quit => f.write_str("Quit"),
        }
    }
}

impl fmt::Debug for HostQuestion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadClipboard => f.write_str("ReadClipboard"),
            Self::PickFiles(options) => f.debug_tuple("PickFiles").field(options).finish(),
            Self::PickFolder(options) => f.debug_tuple("PickFolder").field(options).finish(),
            Self::ReadCredential { url } => {
                f.debug_struct("ReadCredential").field("url", url).finish()
            }
            Self::WriteCredential { url, .. } => f
                .debug_struct("WriteCredential")
                .field("url", url)
                .finish_non_exhaustive(),
            Self::DeleteCredential { url } => f
                .debug_struct("DeleteCredential")
                .field("url", url)
                .finish(),
        }
    }
}

impl fmt::Debug for HostAnswer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Clipboard(text) => write!(
                f,
                "Clipboard({})",
                if text.is_some() { "<redacted>" } else { "None" }
            ),
            Self::Picked(uris) => f.debug_tuple("Picked").field(uris).finish(),
            Self::Credential(credential) => write!(
                f,
                "Credential({})",
                if credential.is_some() {
                    "<redacted>"
                } else {
                    "None"
                }
            ),
            Self::Done => f.write_str("Done"),
            Self::Failed(message) => f.debug_tuple("Failed").field(message).finish(),
        }
    }
}

impl fmt::Debug for ImeEdit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImeEdit")
            .field("base_serial", &self.base_serial)
            .field("change", &self.change)
            .finish()
    }
}

impl fmt::Debug for ImeChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Commit { new_cursor, .. } => f
                .debug_struct("Commit")
                .field("new_cursor", new_cursor)
                .finish_non_exhaustive(),
            Self::Compose { new_cursor, .. } => f
                .debug_struct("Compose")
                .field("new_cursor", new_cursor)
                .finish_non_exhaustive(),
            Self::SetComposingRegion { start, end } => f
                .debug_struct("SetComposingRegion")
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::FinishComposing => f.write_str("FinishComposing"),
            Self::DeleteSurrounding { before, after } => f
                .debug_struct("DeleteSurrounding")
                .field("before", before)
                .field("after", after)
                .finish(),
            Self::DeleteSurroundingCodePoints { before, after } => f
                .debug_struct("DeleteSurroundingCodePoints")
                .field("before", before)
                .field("after", after)
                .finish(),
            Self::SetSelection { start, end } => f
                .debug_struct("SetSelection")
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::Action(action) => f.debug_tuple("Action").field(action).finish(),
            Self::Menu(action) => f.debug_tuple("Menu").field(action).finish(),
            Self::BeginBatch => f.write_str("BeginBatch"),
            Self::EndBatch => f.write_str("EndBatch"),
        }
    }
}

impl fmt::Debug for ImeSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImeSnapshot")
            .field("serial", &self.serial)
            .field("text_start", &self.text_start)
            .field("document_len", &self.document_len)
            .field("selection", &self.selection)
            .field("composing", &self.composing)
            .finish_non_exhaustive()
    }
}
