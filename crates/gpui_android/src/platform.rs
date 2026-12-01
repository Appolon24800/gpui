//! GPUI's `Platform` for Android. Lane a6-services owns this module.
//!
//! Anything Sonora reaches during startup is a safe default rather than `unimplemented!`, so the
//! app can launch before the lanes land. Credentials report an error instead of "nothing stored",
//! because Sonora would otherwise generate a new vault key.

use std::{
    cell::{OnceCell, RefCell},
    ffi::OsString,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use anyhow::{Result, anyhow};
use futures::channel::oneshot;
use gpui::{
    Action, ActivityGuard, AnyWindowHandle, BackgroundExecutor, ClipboardItem, CursorStyle,
    DummyKeyboardMapper, ForegroundExecutor, Keymap, Menu, MenuItem, PathPromptOptions, Platform,
    PlatformDisplay, PlatformKeyboardLayout, PlatformKeyboardMapper, PlatformTextSystem,
    PlatformWindow, Task, ThermalState, WindowAppearance, WindowParams,
};

use crate::{
    Backend, HostAnswer, HostCommand, HostEvents, HostPort, HostQuestion, contract,
    dispatcher::{AndroidDispatcher, MainTasks},
    input::AndroidKeyboardLayout,
    looper,
    looper::Looper,
    text, window,
};

/// The Android implementation of GPUI's [`Platform`].
pub struct AndroidPlatform {
    backend: Rc<Backend>,
    background_executor: BackgroundExecutor,
    foreground_executor: ForegroundExecutor,
    text_system: OnceCell<Arc<dyn PlatformTextSystem>>,
    main_receiver: RefCell<Option<MainTasks>>,
    events: RefCell<Option<HostEvents>>,
}

/// Stands in for a host when a headless platform is built before `install`, so an executor can
/// exist. It drops commands and fails questions.
struct DetachedPort;

impl HostPort for DetachedPort {
    fn send(&self, command: HostCommand) {
        log::warn!("android: no host for {command:?}");
    }

    fn ask(&self, question: HostQuestion) -> oneshot::Receiver<HostAnswer> {
        log::warn!("android: no host for {question:?}");
        let (reply, receiver) = oneshot::channel();
        reply
            .send(HostAnswer::Failed("no host is installed".to_owned()))
            .ok();
        receiver
    }

    fn a11y(&self) -> Option<Arc<dyn crate::A11yBridge>> {
        None
    }
}

impl AndroidPlatform {
    /// Builds the platform around the host given to [`crate::install`].
    ///
    /// Call this on `gpui-main`, which becomes GPUI's main thread.
    ///
    /// # Panics
    ///
    /// Panics if no host is installed, unless `headless` is true.
    pub fn new(headless: bool) -> Self {
        let port = match contract::installed_port() {
            Some(port) => port,
            None if headless => Arc::new(DetachedPort),
            None => panic!("gpui_android::install must run before gpui_platform::application"),
        };
        Self::build(port, None)
    }

    /// Builds a platform around an explicit host, leaving process-wide state alone. Tests use
    /// this so each can have its own [`crate::FakeHost`].
    pub fn with_host(port: Arc<dyn HostPort>, events: HostEvents) -> Self {
        Self::build(port, Some(events))
    }

    fn build(port: Arc<dyn HostPort>, events: Option<HostEvents>) -> Self {
        let looper = Arc::new(Looper::default());
        let (dispatcher, main_receiver) = AndroidDispatcher::new(looper.clone());
        let dispatcher = Arc::new(dispatcher);
        let backend = Backend::new(port, looper);
        window::watch_surfaces(&backend);
        Self {
            backend,
            background_executor: BackgroundExecutor::new(dispatcher.clone()),
            foreground_executor: ForegroundExecutor::new(dispatcher),
            text_system: OnceCell::new(),
            main_receiver: RefCell::new(Some(main_receiver)),
            events: RefCell::new(events),
        }
    }
}

impl Platform for AndroidPlatform {
    fn background_executor(&self) -> BackgroundExecutor {
        self.background_executor.clone()
    }

    fn foreground_executor(&self) -> ForegroundExecutor {
        self.foreground_executor.clone()
    }

    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.get_or_init(text::text_system).clone()
    }

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        on_finish_launching();
        let events = self
            .events
            .borrow_mut()
            .take()
            .or_else(contract::take_installed_events);
        let main_receiver = self
            .main_receiver
            .borrow_mut()
            .take()
            .expect("the android platform can only run once");
        looper::run(&self.backend, main_receiver, events);
    }

    fn quit(&self) {
        // a6-services: run the `on_quit` callback first.
        self.backend.port.send(HostCommand::Quit);
        self.backend.looper.quit();
    }

    fn restart(&self, _binary_path: Option<PathBuf>, _arguments: Vec<OsString>) {
        // a6-services: Android cannot relaunch a process from inside it.
        log::warn!("android: restart is not supported");
    }

    fn activate(&self, _ignoring_other_apps: bool) {
        // a6-services: documented no-op, Android decides which app is in front.
    }

    fn hide(&self) {
        // a6-services: documented no-op.
    }

    fn hide_other_apps(&self) {
        // a6-services: documented no-op.
    }

    fn unhide_other_apps(&self) {
        // a6-services: documented no-op.
    }

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.backend.display.current().into_iter().collect()
    }

    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        self.backend.display.current()
    }

    fn on_displays_changed(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: store and call from `display::on_configuration`.
    }

    fn active_window(&self) -> Option<AnyWindowHandle> {
        window::active(&self.backend)
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        options: WindowParams,
    ) -> Result<Box<dyn PlatformWindow>> {
        window::open(&self.backend, handle, options)
    }

    fn window_appearance(&self) -> WindowAppearance {
        self.backend.display.appearance()
    }

    fn open_url(&self, url: &str) {
        self.backend.port.send(HostCommand::OpenUrl(url.to_owned()));
    }

    fn on_open_urls(&self, _callback: Box<dyn FnMut(Vec<String>)>) {
        // a6-services: store and call from `services::on_open_urls`.
    }

    fn register_url_scheme(&self, _url: &str) -> Task<Result<()>> {
        // a6-services: documented no-op, schemes are declared in the manifest.
        Task::ready(Ok(()))
    }

    fn prompt_for_paths(
        &self,
        _options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        // a6-services: ask the host with `HostQuestion::PickFiles` or `PickFolder`.
        failed_prompt("the android file picker is not available yet")
    }

    fn prompt_for_new_path(
        &self,
        _directory: &Path,
        _suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        // a6-services: decide how a save dialog maps onto the document picker.
        failed_prompt("the android save dialog is not available yet")
    }

    fn can_select_mixed_files_and_dirs(&self) -> bool {
        false
    }

    fn reveal_path(&self, _path: &Path) {
        // a6-services: documented no-op, Android has no file manager to reveal in.
    }

    fn open_with_system(&self, _path: &Path) {
        // a6-services: open through the host.
    }

    fn on_quit(&self, _callback: Box<dyn FnMut() -> bool>) {
        // a6-services: store and call from `quit`.
    }

    /// Runs on `gpui-main` when a surface arrives with no window open, even if it came first.
    fn on_reopen(&self, callback: Box<dyn FnMut()>) {
        window::set_reopen(&self.backend, &self.foreground_executor, callback);
    }

    fn on_system_sleep(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: documented no-op.
    }

    fn on_system_wake(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: documented no-op.
    }

    fn on_app_lifecycle(&self, callback: Box<dyn FnMut(gpui::AppLifecyclePhase)>) {
        self.backend.lifecycle.set_callback(callback);
    }

    fn on_memory_warning(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: store and call from `services::on_trim_memory`.
    }

    fn set_menus(&self, _menus: Vec<Menu>, _keymap: &Keymap) {
        // a6-services: documented no-op, Android has no app menu.
    }

    fn set_dock_menu(&self, _menu: Vec<MenuItem>, _keymap: &Keymap) {
        // a6-services: documented no-op.
    }

    fn on_app_menu_action(&self, _callback: Box<dyn FnMut(&dyn Action)>) {
        // a6-services: documented no-op.
    }

    fn on_will_open_app_menu(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: documented no-op.
    }

    fn on_validate_app_menu_command(&self, _callback: Box<dyn FnMut(&dyn Action) -> bool>) {
        // a6-services: documented no-op.
    }

    fn thermal_state(&self) -> ThermalState {
        // a6-services: report the last `HostEvent::Thermal`.
        ThermalState::Nominal
    }

    fn on_thermal_state_change(&self, _callback: Box<dyn FnMut()>) {
        // a6-services: store and call from `services::on_thermal`.
    }

    fn prevent_idle_sleep(&self, _reason: &str) -> Task<Result<ActivityGuard>> {
        // a6-services: decide whether this maps to `HostCommand::KeepScreenOn`.
        Task::ready(Ok(ActivityGuard::noop()))
    }

    fn app_path(&self) -> Result<PathBuf> {
        Ok(std::env::current_exe()?)
    }

    fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        Err(anyhow!("android has no auxiliary executable {name}"))
    }

    fn set_cursor_style(&self, _style: CursorStyle) {
        // a4-input: set the pointer icon for an attached mouse.
    }

    fn hide_cursor_until_mouse_moves(&self) {
        // a4-input: documented no-op until a mouse cursor is handled.
    }

    fn is_cursor_visible(&self) -> bool {
        // a4-input: report whether a mouse pointer is showing.
        false
    }

    fn should_auto_hide_scrollbars(&self) -> bool {
        true
    }

    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        // a6-services: Android's clipboard is read through `read_from_clipboard_async`.
        None
    }

    fn write_to_clipboard(&self, item: ClipboardItem) {
        // a6-services: carry non-text entries too.
        if let Some(text) = item.text() {
            self.backend.port.send(HostCommand::WriteClipboard(text));
        }
    }

    #[cfg(target_os = "linux")]
    fn read_from_primary(&self) -> Option<ClipboardItem> {
        None
    }

    #[cfg(target_os = "linux")]
    fn write_to_primary(&self, _item: ClipboardItem) {}

    fn write_credentials(&self, _url: &str, _username: &str, _password: &[u8]) -> Task<Result<()>> {
        // a6-services: ask the host with `HostQuestion::WriteCredential`.
        Task::ready(Err(no_credentials()))
    }

    fn read_credentials(&self, _url: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        // a6-services: ask the host with `HostQuestion::ReadCredential`. This must stay an error
        // until then: `Ok(None)` would make Sonora's vault generate a new key.
        Task::ready(Err(no_credentials()))
    }

    fn delete_credentials(&self, _url: &str) -> Task<Result<()>> {
        // a6-services: ask the host with `HostQuestion::DeleteCredential`.
        Task::ready(Err(no_credentials()))
    }

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        Box::new(AndroidKeyboardLayout)
    }

    fn keyboard_mapper(&self) -> Rc<dyn PlatformKeyboardMapper> {
        Rc::new(DummyKeyboardMapper)
    }

    fn on_keyboard_layout_change(&self, _callback: Box<dyn FnMut()>) {
        // a4-input: call when a hardware keyboard changes.
    }
}

/// The error credentials report until a6-services connects them.
fn no_credentials() -> anyhow::Error {
    anyhow!("the android credential store is not available yet")
}

/// A path prompt that has already failed with `message`.
fn failed_prompt<T>(message: &'static str) -> oneshot::Receiver<Result<T>> {
    let (reply, receiver) = oneshot::channel();
    reply.send(Err(anyhow!(message))).ok();
    receiver
}
