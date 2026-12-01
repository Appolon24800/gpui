//! The single GPUI window. Lane a3-window owns this module.
//!
//! The window belongs to the process, not to an Activity. It opens on the first surface and stays
//! open while surfaces come and go, so rotation, backgrounding and Activity recreation keep all
//! UI state. Android owns the window's size and placement, so desktop window controls do nothing.

mod reopen;

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
};

use anyhow::{Result, anyhow};
use futures::channel::oneshot;
use gpui::{
    AnyWindowHandle, AppLifecyclePhase, Bounds, Capslock, DispatchEventResult, Edges, GpuSpecs,
    HeadlessAtlas, Modifiers, Pixels, PlatformAtlas, PlatformDisplay, PlatformInput,
    PlatformInputHandler, PlatformWindow, Point, PromptButton, PromptLevel, RequestFrameOptions,
    Scene, Size, WindowAppearance, WindowBackgroundAppearance, WindowBounds, WindowControlArea,
    WindowControls, WindowInsets, WindowParams, WindowVisibility, point, px, size,
};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

pub(crate) use reopen::{set_reopen, watch_surfaces};

use crate::{
    Backend, HostCommand, HostConfiguration, HostEdges, HostInsets, frame, renderer, surface,
};

/// The scale used until the host reports a density.
const DEFAULT_SCALE: f32 = 1.0;

/// One callback GPUI registered. It is taken out while it runs, so it can call back in.
type Slot<T> = RefCell<Option<Box<T>>>;

/// The window's state on `gpui-main`. It outlives the window, because the surface and the
/// configuration can arrive first.
#[derive(Default)]
pub(crate) struct State {
    open: Cell<bool>,
    handle: Cell<Option<AnyWindowHandle>>,
    /// Bumped when the window closes, so a callback that was running is not put back.
    generation: Cell<u64>,
    /// The surface size in physical pixels, once the host reports one.
    pixels: Cell<Option<(u32, u32)>>,
    scale: Cell<Option<f32>>,
    /// The size to report until the surface has one.
    fallback: Cell<Size<Pixels>>,
    insets: Cell<HostInsets>,
    active: Cell<bool>,
    visible: Cell<bool>,
    hovered: Cell<bool>,
    back_enabled: Cell<bool>,
    appearance: Cell<Option<WindowAppearance>>,
    display_id: Cell<Option<u64>>,
    /// The focused field, for a5-ime.
    pub(crate) input_handler: RefCell<Option<PlatformInputHandler>>,
    callbacks: Callbacks,
    reopen: reopen::State,
}

/// What GPUI asked to hear about. Callbacks with no Android source are not kept.
#[derive(Default)]
struct Callbacks {
    input: Slot<dyn FnMut(PlatformInput) -> DispatchEventResult>,
    active: Slot<dyn FnMut(bool)>,
    visibility: Slot<dyn FnMut(WindowVisibility)>,
    hover: Slot<dyn FnMut(bool)>,
    resize: Slot<dyn FnMut(Size<Pixels>, f32)>,
    display: Slot<dyn FnMut()>,
    appearance: Slot<dyn FnMut()>,
    insets: Slot<dyn FnMut(WindowInsets)>,
    back: Slot<dyn FnMut()>,
}

/// The process's one GPUI window.
pub(crate) struct AndroidWindow {
    backend: Rc<Backend>,
    title: String,
    background: Cell<WindowBackgroundAppearance>,
    /// The renderer's atlas, which survives surface and device changes. A build with no GPU has
    /// none, so a headless atlas lets painting run in fake-host tests.
    atlas: Arc<dyn PlatformAtlas>,
}

impl State {
    /// Whether the window is open.
    pub(crate) fn is_open(&self) -> bool {
        self.open.get()
    }

    fn scale(&self) -> f32 {
        self.scale.get().unwrap_or(DEFAULT_SCALE)
    }

    /// Stores a scale, ignoring a value that could not be divided by.
    fn set_scale(&self, scale: f32) {
        if scale.is_finite() && scale > 0.0 {
            self.scale.set(Some(scale));
        }
    }

    fn content_size(&self) -> Size<Pixels> {
        let Some((width, height)) = self.pixels.get() else {
            return self.fallback.get();
        };
        let scale = self.scale();
        size(px(width as f32 / scale), px(height as f32 / scale))
    }

    /// The current insets in logical pixels.
    fn logical_insets(&self) -> WindowInsets {
        let insets = self.insets.get();
        let scale = self.scale();
        WindowInsets {
            safe_area: logical_edges(insets.safe_area, scale),
            ime: logical_edges(insets.ime, scale),
        }
    }

    /// Runs a callback with no borrow held. If the window closed meanwhile it is dropped.
    fn call<T: ?Sized>(&self, slot: &Slot<T>, run: impl FnOnce(&mut T)) {
        let Some(mut callback) = slot.borrow_mut().take() else {
            return;
        };
        let generation = self.generation.get();
        run(&mut callback);
        if self.generation.get() != generation {
            return;
        }
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(callback);
        }
    }

    /// Tells GPUI what moved since `before`, a size and scale read earlier.
    fn report_geometry(&self, before: (Size<Pixels>, f32)) {
        let now = (self.content_size(), self.scale());
        if now == before {
            return;
        }
        self.call(&self.callbacks.resize, |resize| resize(now.0, now.1));
        if now.1 != before.1 {
            let insets = self.logical_insets();
            self.call(&self.callbacks.insets, |callback| callback(insets));
        }
    }

    /// Marks the window closed and drops everything GPUI registered on it.
    fn close(&self) {
        self.open.set(false);
        self.handle.set(None);
        self.generation.set(self.generation.get() + 1);
        self.input_handler.borrow_mut().take();
        let callbacks = &self.callbacks;
        callbacks.input.borrow_mut().take();
        callbacks.active.borrow_mut().take();
        callbacks.visibility.borrow_mut().take();
        callbacks.hover.borrow_mut().take();
        callbacks.resize.borrow_mut().take();
        callbacks.display.borrow_mut().take();
        callbacks.appearance.borrow_mut().take();
        callbacks.insets.borrow_mut().take();
        callbacks.back.borrow_mut().take();
    }
}

impl AndroidWindow {
    /// Claims the process's window slot and starts from the current phase and configuration.
    fn attach(backend: &Rc<Backend>, fallback: Size<Pixels>, title: String) -> Self {
        let state = &backend.window;
        state.open.set(true);
        state.fallback.set(
            backend
                .display
                .current()
                .map_or(fallback, |display| display.bounds().size),
        );
        state.active.set(backend.lifecycle.is_active());
        state.visible.set(backend.lifecycle.is_visible());
        state.appearance.set(Some(backend.display.appearance()));
        Self {
            backend: backend.clone(),
            title,
            background: Cell::new(WindowBackgroundAppearance::Opaque),
            atlas: renderer::sprite_atlas(backend)
                .unwrap_or_else(|| Arc::new(HeadlessAtlas::default())),
        }
    }

    fn state(&self) -> &State {
        &self.backend.window
    }
}

impl Drop for AndroidWindow {
    fn drop(&mut self) {
        if self.backend.window.back_enabled.replace(false) {
            self.backend.port.send(HostCommand::SetBackEnabled(false));
        }
        frame::clear_callback(&self.backend);
        self.backend.window.close();
    }
}

/// Opens the window. Android has one, and it needs a surface to exist.
pub(crate) fn open(
    backend: &Rc<Backend>,
    handle: AnyWindowHandle,
    params: WindowParams,
) -> Result<Box<dyn PlatformWindow>> {
    if backend.window.is_open() {
        return Err(anyhow!("cannot open a second window on android"));
    }
    if !surface::is_attached(backend) {
        return Err(anyhow!("cannot open a window before the first surface"));
    }
    let title = params
        .titlebar
        .and_then(|titlebar| titlebar.title)
        .map(|title| title.to_string())
        .unwrap_or_default();
    let window = AndroidWindow::attach(backend, params.bounds.size, title);
    backend.window.handle.set(Some(handle));
    Ok(Box::new(window))
}

/// The window, while the app is in front and receiving input.
pub(crate) fn active(backend: &Rc<Backend>) -> Option<AnyWindowHandle> {
    backend
        .lifecycle
        .is_active()
        .then(|| backend.window.handle.get())
        .flatten()
}

/// The system bars, cutout or keyboard moved.
pub(crate) fn on_insets(backend: &Rc<Backend>, insets: HostInsets) {
    let state = &backend.window;
    if state.insets.replace(insets) == insets {
        return;
    }
    let logical = state.logical_insets();
    state.call(&state.callbacks.insets, |callback| callback(logical));
}

/// The user performed the system back action.
///
/// With nothing to handle it, this tells the host to stop intercepting back, so the user is never
/// left with a back gesture that does nothing.
pub(crate) fn on_back(backend: &Rc<Backend>) {
    let state = &backend.window;
    if !state.back_enabled.get() || state.callbacks.back.borrow().is_none() {
        backend.port.send(HostCommand::SetBackEnabled(false));
        return;
    }
    state.call(&state.callbacks.back, |callback| callback());
}

/// Reports the new lifecycle phase to the window.
///
/// A recreated Activity starts with back disabled, so the current choice is sent again when one
/// comes to the foreground.
pub(crate) fn on_phase(backend: &Rc<Backend>) {
    let state = &backend.window;
    let active = backend.lifecycle.is_active();
    if state.active.replace(active) != active {
        state.call(&state.callbacks.active, |callback| callback(active));
    }
    let visible = backend.lifecycle.is_visible();
    if state.visible.replace(visible) != visible {
        let visibility = match visible {
            true => WindowVisibility::Visible,
            false => WindowVisibility::Hidden,
        };
        state.call(&state.callbacks.visibility, |callback| callback(visibility));
    }
    if backend.lifecycle.phase() == Some(AppLifecyclePhase::Foreground) && state.back_enabled.get()
    {
        backend.port.send(HostCommand::SetBackEnabled(true));
    }
}

/// Applies a configuration change. `display::on_configuration` has already run.
pub(crate) fn on_configuration(backend: &Rc<Backend>, configuration: &HostConfiguration) {
    let state = &backend.window;
    let before = (state.content_size(), state.scale());
    state.set_scale(configuration.density);
    state.report_geometry(before);

    let display_id = Some(configuration.display_id);
    if state.display_id.replace(display_id) != display_id {
        state.call(&state.callbacks.display, |callback| callback());
    }
    let appearance = Some(backend.display.appearance());
    if state.is_open() && state.appearance.replace(appearance) != appearance {
        state.call(&state.callbacks.appearance, |callback| callback());
    }
}

/// The surface changed size, as on rotation, split-screen or folding. An empty size is ignored,
/// since it says nothing about the space the app will get next.
fn on_surface_changed(backend: &Rc<Backend>, width: u32, height: u32, scale: f32) {
    if width == 0 || height == 0 {
        return;
    }
    let state = &backend.window;
    let before = (state.content_size(), state.scale());
    state.pixels.set(Some((width, height)));
    state.set_scale(scale);
    state.report_geometry(before);
}

/// Sends input to GPUI, returning `None` when no window is listening. For a4-input.
#[allow(dead_code, reason = "a4-input delivers its events through this")]
pub(crate) fn dispatch_input(
    backend: &Rc<Backend>,
    input: PlatformInput,
) -> Option<DispatchEventResult> {
    let state = &backend.window;
    let mut result = None;
    state.call(&state.callbacks.input, |callback| {
        result = Some(callback(input));
    });
    result
}

/// Records whether a mouse or stylus is over the window. For a4-input.
#[allow(dead_code, reason = "a4-input reports hover through this")]
pub(crate) fn set_hovered(backend: &Rc<Backend>, hovered: bool) {
    let state = &backend.window;
    if state.hovered.replace(hovered) != hovered {
        state.call(&state.callbacks.hover, |callback| callback(hovered));
    }
}

impl HasWindowHandle for AndroidWindow {
    /// Always unavailable. Android can destroy the surface on any loop turn, so a handle could not
    /// stay valid for as long as this borrow promises. The renderer holds the surface itself.
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Err(HandleError::Unavailable)
    }
}

impl HasDisplayHandle for AndroidWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::android())
    }
}

impl PlatformWindow for AndroidWindow {
    fn bounds(&self) -> Bounds<Pixels> {
        Bounds::new(point(px(0.), px(0.)), self.state().content_size())
    }

    fn is_maximized(&self) -> bool {
        false
    }

    fn window_bounds(&self) -> WindowBounds {
        WindowBounds::Windowed(self.bounds())
    }

    fn content_size(&self) -> Size<Pixels> {
        self.state().content_size()
    }

    /// Android decides the window's size.
    fn resize(&mut self, _size: Size<Pixels>) {}

    fn scale_factor(&self) -> f32 {
        self.state().scale()
    }

    fn appearance(&self) -> WindowAppearance {
        self.backend.display.appearance()
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        self.backend.display.current()
    }

    fn mouse_position(&self) -> Point<Pixels> {
        // a4-input: report the last pointer position.
        Point::default()
    }

    fn modifiers(&self) -> Modifiers {
        // a4-input: report held modifiers.
        Modifiers::default()
    }

    fn capslock(&self) -> Capslock {
        // a4-input: report caps lock.
        Capslock::default()
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        *self.state().input_handler.borrow_mut() = Some(input_handler);
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.state().input_handler.borrow_mut().take()
    }

    /// Returns `None` so GPUI draws its own prompt inside the window.
    fn prompt(
        &self,
        _level: PromptLevel,
        _msg: &str,
        _detail: Option<&str>,
        _answers: &[PromptButton],
    ) -> Option<oneshot::Receiver<usize>> {
        None
    }

    /// Android decides which app is in front.
    fn activate(&self) {}

    fn is_active(&self) -> bool {
        self.state().active.get()
    }

    fn visibility(&self) -> WindowVisibility {
        match self.state().visible.get() {
            true => WindowVisibility::Visible,
            false => WindowVisibility::Hidden,
        }
    }

    fn is_hovered(&self) -> bool {
        self.state().hovered.get()
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.background.get()
    }

    fn set_title(&mut self, title: &str) {
        title.clone_into(&mut self.title);
    }

    fn get_title(&self) -> String {
        self.title.clone()
    }

    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.background.set(background_appearance);
        let transparent = !matches!(background_appearance, WindowBackgroundAppearance::Opaque);
        renderer::set_transparent(&self.backend, transparent);
    }

    /// Android has no minimize for an app to call.
    fn minimize(&self) {}

    /// Android has no maximize for an app to call.
    fn zoom(&self) {}

    /// The window already fills the space Android gives it.
    fn toggle_fullscreen(&self) {}

    fn is_fullscreen(&self) -> bool {
        false
    }

    fn window_controls(&self) -> WindowControls {
        WindowControls {
            fullscreen: false,
            maximize: false,
            minimize: false,
            window_menu: false,
        }
    }

    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        Some(frame::waker(&self.backend))
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        frame::set_callback(&self.backend, callback);
    }

    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>) {
        *self.state().callbacks.input.borrow_mut() = Some(callback);
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        *self.state().callbacks.active.borrow_mut() = Some(callback);
    }

    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        *self.state().callbacks.visibility.borrow_mut() = Some(callback);
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        *self.state().callbacks.hover.borrow_mut() = Some(callback);
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        *self.state().callbacks.resize.borrow_mut() = Some(callback);
    }

    /// An Android window never moves.
    fn on_moved(&self, _callback: Box<dyn FnMut()>) {}

    fn on_display_changed(&self, callback: Box<dyn FnMut()>) {
        *self.state().callbacks.display.borrow_mut() = Some(callback);
    }

    /// Android has no close button to ask about.
    fn on_should_close(&self, _callback: Box<dyn FnMut() -> bool>) {}

    /// Android has no window controls to hit.
    fn on_hit_test_window_control(&self, _callback: Box<dyn FnMut() -> Option<WindowControlArea>>) {
    }

    /// The system never closes this window: it outlives every Activity.
    fn on_close(&self, _callback: Box<dyn FnOnce()>) {}

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        *self.state().callbacks.appearance.borrow_mut() = Some(callback);
    }

    fn draw(&self, scene: &Scene) {
        renderer::draw(&self.backend, scene);
    }

    fn schedule_frame(&self) {
        frame::schedule(&self.backend);
    }

    /// Presenting an unchanged frame would only waste battery.
    fn presents_to_hold_refresh_rate(&self) -> bool {
        false
    }

    fn can_release_idle_gpu_memory(&self) -> bool {
        true
    }

    fn release_idle_gpu_memory(&self) {
        renderer::release_idle_gpu_memory(&self.backend);
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        renderer::is_subpixel_rendering_supported()
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        renderer::gpu_specs(&self.backend)
    }

    fn update_ime_position(&self, _bounds: Bounds<Pixels>) {
        // a5-ime: tell the keyboard where the caret is.
    }

    fn insets(&self) -> WindowInsets {
        self.state().logical_insets()
    }

    fn on_insets_changed(&self, callback: Box<dyn FnMut(WindowInsets)>) {
        *self.state().callbacks.insets.borrow_mut() = Some(callback);
    }

    fn set_back_handler(&self, callback: Box<dyn FnMut()>) {
        *self.state().callbacks.back.borrow_mut() = Some(callback);
    }

    /// Tells the host whether to intercept back, which is what lets Android play its predictive
    /// animation when the app has nothing to go back to.
    fn set_back_enabled(&self, enabled: bool) {
        if self.state().back_enabled.replace(enabled) != enabled {
            self.backend.port.send(HostCommand::SetBackEnabled(enabled));
        }
    }
}

/// Converts physical edges to logical pixels.
fn logical_edges(edges: HostEdges, scale: f32) -> Edges<Pixels> {
    Edges {
        top: px(edges.top / scale),
        right: px(edges.right / scale),
        bottom: px(edges.bottom / scale),
        left: px(edges.left / scale),
    }
}

#[cfg(all(test, feature = "fake-host"))]
mod tests {
    use std::{
        future::{Future, poll_fn},
        sync::mpsc,
        task::Poll,
        thread,
        time::Duration,
    };

    use gpui::{
        AnyWindowHandle, App, AppContext as _, Application, AsyncApp, Context, Empty, IntoElement,
        Platform, QuitMode, Render, Window, WindowOptions,
    };

    use super::*;
    use crate::{
        AndroidPlatform, FakeHost, HostEvent, HostOrientation, SurfaceRelease, looper::Looper,
    };

    /// How long an app test may run before it is treated as hung.
    const WATCHDOG: Duration = Duration::from_secs(60);

    /// Enough loop turns for a queued event, its signal and a reopen task to finish.
    const SETTLE_TURNS: usize = 32;

    struct Blank;

    impl Render for Blank {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            Empty
        }
    }

    /// What a test script drives the running app with.
    struct Driver {
        host: Arc<FakeHost>,
        platform: Rc<AndroidPlatform>,
        reopens: Rc<Cell<usize>>,
        cx: AsyncApp,
    }

    impl Driver {
        /// Lets everything already queued run to completion.
        async fn settle(&self) {
            for _ in 0..SETTLE_TURNS {
                yield_now().await;
            }
        }

        fn windows(&self) -> Vec<AnyWindowHandle> {
            self.cx.update(|cx| cx.windows())
        }

        fn window<R>(&self, read: impl FnOnce(&mut Window) -> R) -> R {
            let handle = self.windows()[0];
            self.cx
                .update(|cx| handle.update(cx, |_, window, _| read(window)))
                .expect("the window is open")
        }

        fn phase(&self, phase: AppLifecyclePhase) {
            self.host.inject(HostEvent::Lifecycle(phase));
        }

        fn resize(&self, width: u32, height: u32, scale: f32) {
            self.host.inject(HostEvent::SurfaceChanged {
                width,
                height,
                scale,
            });
        }

        /// Creates a surface and gives it a usable size, which is what makes it `Ready`.
        fn surface(&self) -> crate::FakeSurface {
            let surface = self.host.create_surface();
            self.resize(1080, 2400, 3.0);
            surface
        }
    }

    /// Gives the loop one turn.
    async fn yield_now() {
        let mut yielded = false;
        poll_fn(|cx| match yielded {
            true => Poll::Ready(()),
            false => {
                yielded = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        })
        .await;
    }

    /// Runs `script` inside a real GPUI app on the fake host. `before` runs ahead of launch, and
    /// `register` chooses whether the reopen callback is set at startup, as Sonora does.
    fn run_app<F, Fut>(before: impl FnOnce(&FakeHost), register: bool, script: F) -> Arc<FakeHost>
    where
        F: FnOnce(Driver) -> Fut + 'static,
        Fut: Future<Output = ()> + 'static,
    {
        let (finished, watchdog) = mpsc::channel::<()>();
        thread::spawn(move || {
            if let Err(mpsc::RecvTimeoutError::Timeout) = watchdog.recv_timeout(WATCHDOG) {
                eprintln!("window test hung");
                std::process::abort();
            }
        });

        let (host, events) = FakeHost::new();
        before(&host);
        let platform = Rc::new(AndroidPlatform::with_host(host.clone(), events));
        // Sonora quits only when asked, because the app outlives its window on Android.
        let app = Application::with_platform(platform.clone()).with_quit_mode(QuitMode::Explicit);
        let reopens = Rc::new(Cell::new(0));
        if register {
            let count = reopens.clone();
            app.on_reopen(move |cx| {
                count.set(count.get() + 1);
                open_blank(cx).ok();
            });
        }

        let driver_host = host.clone();
        let completed = Rc::new(Cell::new(false));
        let reached_end = completed.clone();
        app.run(move |cx| {
            let driver = Driver {
                host: driver_host,
                platform,
                reopens,
                cx: cx.to_async(),
            };
            cx.spawn(async move |cx| {
                script(driver).await;
                reached_end.set(true);
                cx.update(|cx| cx.quit());
            })
            .detach();
        });
        finished.send(()).ok();
        assert!(completed.get(), "the app quit before the test script ended");
        host
    }

    fn open_blank(cx: &mut App) -> Result<()> {
        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Blank))
            .map(|_| ())
    }

    fn insets(top: f32, bottom: f32) -> HostInsets {
        HostInsets {
            safe_area: HostEdges {
                top,
                bottom,
                ..HostEdges::default()
            },
            ..HostInsets::default()
        }
    }

    fn configuration(dark: bool, density: f32, display_id: u64) -> HostConfiguration {
        HostConfiguration {
            dark,
            density,
            font_scale: 1.0,
            screen_width_dp: 400,
            screen_height_dp: 800,
            smallest_width_dp: 400,
            orientation: HostOrientation::Portrait,
            locale: "en-US".to_owned(),
            display_id,
            display_width: 1080,
            display_height: 2400,
            refresh_rate: 60.0,
            reduce_motion: false,
        }
    }

    /// A window with no `Application` around it, for the methods GPUI does not expose.
    fn bare_window() -> (Arc<FakeHost>, Rc<Backend>, AndroidWindow) {
        let (host, _events) = FakeHost::new();
        let backend = Backend::new(host.clone(), Arc::new(Looper::default()));
        let window = AndroidWindow::attach(&backend, size(px(100.), px(200.)), "Sonora".into());
        (host, backend, window)
    }

    #[test]
    fn a_service_only_start_opens_no_window() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.settle().await;
                assert_eq!(driver.reopens.get(), 0);
                assert!(driver.windows().is_empty());

                let opened = driver.cx.update(open_blank);
                assert!(opened.is_err(), "a window needs a surface");
                assert!(driver.windows().is_empty());
            },
        );
    }

    #[test]
    fn a_first_surface_arriving_late_opens_the_window_once() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.phase(AppLifecyclePhase::Foreground);
                driver.phase(AppLifecyclePhase::Active);
                driver.settle().await;
                assert!(driver.windows().is_empty());

                driver.host.create_surface();
                driver.resize(1080, 2400, 3.0);
                driver.settle().await;

                assert_eq!(driver.reopens.get(), 1);
                assert_eq!(driver.windows().len(), 1);
                assert_eq!(driver.window(|window| window.scale_factor()), 3.0);
                assert_eq!(
                    driver.window(|window| window.viewport_size()),
                    size(px(360.), px(800.))
                );
                assert!(driver.window(|window| window.is_window_active()));
            },
        );
    }

    #[test]
    fn a_surface_queued_before_launch_opens_the_window() {
        run_app(
            |host| {
                host.create_surface();
                host.inject(HostEvent::SurfaceChanged {
                    width: 1080,
                    height: 2400,
                    scale: 3.0,
                });
            },
            true,
            |driver| async move {
                driver.settle().await;
                assert_eq!(driver.reopens.get(), 1);
                assert_eq!(driver.windows().len(), 1);
            },
        );
    }

    #[test]
    fn a_surface_before_the_callback_opens_once_it_registers() {
        run_app(
            |_| {},
            false,
            |driver| async move {
                driver.surface();
                driver.settle().await;
                assert!(driver.windows().is_empty());

                let count = driver.reopens.clone();
                let cx = driver.cx.clone();
                driver.platform.on_reopen(Box::new(move || {
                    count.set(count.get() + 1);
                    cx.update(open_blank).ok();
                }));
                assert_eq!(driver.reopens.get(), 0, "it must not run while registering");

                driver.settle().await;
                assert_eq!(driver.reopens.get(), 1);
                assert_eq!(driver.windows().len(), 1);
            },
        );
    }

    #[test]
    fn a_surface_gone_before_the_callback_opens_nothing() {
        run_app(
            |_| {},
            false,
            |driver| async move {
                driver.surface();
                let ack = driver.host.destroy_surface();
                driver.settle().await;
                assert_eq!(
                    ack.wait_timeout(Duration::ZERO),
                    Some(SurfaceRelease::Completed)
                );

                let count = driver.reopens.clone();
                driver
                    .platform
                    .on_reopen(Box::new(move || count.set(count.get() + 1)));
                driver.settle().await;
                assert_eq!(driver.reopens.get(), 0);
            },
        );
    }

    #[test]
    fn activity_recreation_keeps_the_window() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.phase(AppLifecyclePhase::Foreground);
                driver.phase(AppLifecyclePhase::Active);
                let first = driver.host.create_surface();
                driver.resize(1080, 2400, 3.0);
                driver.settle().await;
                let window = driver.windows()[0];

                driver.phase(AppLifecyclePhase::Inactive);
                driver.phase(AppLifecyclePhase::Background);
                let ack = driver.host.destroy_surface();
                driver.phase(AppLifecyclePhase::Disconnected);
                driver.settle().await;
                assert_eq!(
                    ack.wait_timeout(Duration::ZERO),
                    Some(SurfaceRelease::Completed)
                );
                assert!(first.is_released());
                assert_eq!(driver.windows(), [window]);
                assert!(!driver.window(|window| window.is_visible()));
                assert!(!driver.window(|window| window.is_window_active()));

                driver.phase(AppLifecyclePhase::Foreground);
                driver.phase(AppLifecyclePhase::Active);
                driver.host.create_surface();
                driver.resize(2400, 1080, 3.0);
                driver.settle().await;

                assert_eq!(driver.reopens.get(), 1, "the window must not reopen");
                assert_eq!(driver.windows(), [window]);
                assert!(driver.window(|window| window.is_visible()));
                assert!(driver.window(|window| window.is_window_active()));
                assert_eq!(
                    driver.window(|window| window.viewport_size()),
                    size(px(800.), px(360.))
                );
            },
        );
    }

    #[test]
    fn a_closed_window_reopens_on_the_next_surface() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.surface();
                driver.settle().await;
                driver.window(|window| window.remove_window());
                driver.settle().await;
                assert!(driver.windows().is_empty());

                driver.host.destroy_surface();
                driver.surface();
                driver.settle().await;
                assert_eq!(driver.reopens.get(), 2);
                assert_eq!(driver.windows().len(), 1);
            },
        );
    }

    #[test]
    fn a_second_window_is_refused() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.surface();
                driver.settle().await;
                assert!(driver.cx.update(open_blank).is_err());
                assert_eq!(driver.windows().len(), 1);
            },
        );
    }

    #[test]
    fn rotation_split_screen_and_folding_resize_the_window() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver.host.create_surface();
                driver.resize(1080, 2400, 3.0);
                driver.settle().await;

                for (width, height, scale, expected) in [
                    (2400, 1080, 3.0, size(px(800.), px(360.))),
                    (1080, 1200, 3.0, size(px(360.), px(400.))),
                    (2208, 1840, 2.0, size(px(1104.), px(920.))),
                ] {
                    driver.resize(width, height, scale);
                    driver.settle().await;
                    assert_eq!(driver.window(|window| window.viewport_size()), expected);
                    assert_eq!(driver.window(|window| window.scale_factor()), scale);
                }

                driver.resize(0, 0, 2.0);
                driver.settle().await;
                assert_eq!(
                    driver.window(|window| window.viewport_size()),
                    size(px(1104.), px(920.)),
                    "an empty surface keeps the last size"
                );
            },
        );
    }

    #[test]
    fn insets_and_configuration_reach_the_window() {
        run_app(
            |_| {},
            true,
            |driver| async move {
                driver
                    .host
                    .inject(HostEvent::Configuration(configuration(false, 2.0, 0)));
                driver.host.create_surface();
                driver.resize(1080, 2400, 2.0);
                driver.host.inject(HostEvent::Insets(insets(96.0, 48.0)));
                driver.settle().await;
                let safe = driver.window(|window| window.insets()).safe_area;
                assert_eq!((safe.top, safe.bottom), (px(48.), px(24.)));
                assert_eq!(
                    driver.window(|window| window.appearance()),
                    WindowAppearance::Light
                );

                driver
                    .host
                    .inject(HostEvent::Configuration(configuration(true, 3.0, 0)));
                driver.settle().await;
                assert_eq!(
                    driver.window(|window| window.appearance()),
                    WindowAppearance::Dark
                );
                assert_eq!(driver.window(|window| window.scale_factor()), 3.0);
                let safe = driver.window(|window| window.insets()).safe_area;
                assert_eq!((safe.top, safe.bottom), (px(32.), px(16.)));
            },
        );
    }

    #[test]
    fn the_host_is_released_after_the_app_quits() {
        let host = run_app(|_| {}, true, |driver| async move { driver.settle().await });

        let ack = host.destroy_surface();
        assert_eq!(
            ack.wait_timeout(Duration::from_secs(5)),
            Some(SurfaceRelease::Dropped)
        );
        assert!(!host.inject(HostEvent::Back), "the backend is gone");
    }

    #[test]
    fn back_goes_to_the_handler_only_while_enabled() {
        let (host, backend, window) = bare_window();
        let backs = Rc::new(Cell::new(0));
        let count = backs.clone();
        window.set_back_handler(Box::new(move || count.set(count.get() + 1)));

        on_back(&backend);
        assert_eq!(backs.get(), 0);
        assert_eq!(host.take_commands(), [HostCommand::SetBackEnabled(false)]);

        window.set_back_enabled(true);
        window.set_back_enabled(true);
        assert_eq!(host.take_commands(), [HostCommand::SetBackEnabled(true)]);
        on_back(&backend);
        assert_eq!(backs.get(), 1);
        assert!(host.take_commands().is_empty());

        drop(window);
        assert_eq!(host.take_commands(), [HostCommand::SetBackEnabled(false)]);
        assert!(!backend.window.is_open());
    }

    #[test]
    fn a_recreated_activity_is_told_back_is_enabled() {
        let (host, backend, window) = bare_window();
        window.set_back_enabled(true);
        host.take_commands();

        crate::lifecycle::on_phase(&backend, AppLifecyclePhase::Disconnected);
        assert!(host.take_commands().is_empty());
        crate::lifecycle::on_phase(&backend, AppLifecyclePhase::Foreground);
        assert_eq!(host.take_commands(), [HostCommand::SetBackEnabled(true)]);
    }

    #[test]
    fn desktop_window_methods_are_safe_no_ops() {
        let (host, _backend, mut window) = bare_window();
        let before = window.bounds();

        window.resize(size(px(1.), px(1.)));
        window.activate();
        window.minimize();
        window.zoom();
        window.toggle_fullscreen();
        window.on_moved(Box::new(|| panic!("never called")));
        window.on_should_close(Box::new(|| panic!("never called")));
        window.on_hit_test_window_control(Box::new(|| panic!("never called")));
        window.on_close(Box::new(|| panic!("never called")));

        assert_eq!(window.bounds(), before);
        assert!(!window.is_fullscreen());
        assert!(!window.is_maximized());
        assert!(
            window
                .prompt(PromptLevel::Info, "message", None, &[])
                .is_none()
        );
        assert_eq!(
            window.window_controls(),
            WindowControls {
                fullscreen: false,
                maximize: false,
                minimize: false,
                window_menu: false,
            }
        );
        assert!(host.commands().is_empty());
    }

    #[test]
    fn a_callback_that_closes_the_window_is_not_restored() {
        let (_host, backend, window) = bare_window();
        let closer = backend.clone();
        window.on_resize(Box::new(move |_, _| closer.window.close()));

        on_surface_changed(&backend, 100, 100, 1.0);

        assert!(!backend.window.is_open());
        assert!(backend.window.callbacks.resize.borrow().is_none());
    }
}
