//! GPUI's Android platform backend.
//!
//! The crate has no JNI. A host (`android_host` in Sonora) implements [`HostPort`] and feeds
//! [`HostEvent`]s through [`channel`], and all GPUI state stays on the `gpui-main` thread. On
//! desktop Linux the backend compiles only with the `fake-host` feature, for tests.
#![cfg(any(target_os = "android", all(target_os = "linux", feature = "fake-host")))]

mod a11y;
mod contract;
mod dispatcher;
mod display;
#[cfg(feature = "fake-host")]
mod fake;
mod frame;
mod ime;
mod input;
mod lifecycle;
mod looper;
mod platform;
mod renderer;
mod services;
mod surface;
mod text;
mod window;

use std::{rc::Rc, sync::Arc};

pub use contract::*;
#[cfg(feature = "fake-host")]
pub use fake::{FakeHost, FakeSurface};
pub use platform::AndroidPlatform;

/// What the backend's modules share on `gpui-main`.
///
/// Each module keeps its state in its own `State` type, so a lane can grow that type without
/// touching this file.
#[allow(
    dead_code,
    reason = "the lanes read these fields as they fill in their modules"
)]
pub(crate) struct Backend {
    pub(crate) port: Arc<dyn HostPort>,
    pub(crate) looper: Arc<looper::Looper>,
    pub(crate) a11y: a11y::State,
    pub(crate) display: display::State,
    pub(crate) frame: frame::State,
    pub(crate) ime: ime::State,
    pub(crate) input: input::State,
    pub(crate) lifecycle: lifecycle::State,
    pub(crate) renderer: renderer::State,
    pub(crate) services: services::State,
    pub(crate) surface: surface::State,
    pub(crate) text: text::State,
    pub(crate) window: window::State,
}

impl Backend {
    /// Creates the shared state around a host and the loop that serves it.
    pub(crate) fn new(port: Arc<dyn HostPort>, looper: Arc<looper::Looper>) -> Rc<Self> {
        Rc::new(Self {
            port,
            looper,
            a11y: Default::default(),
            display: Default::default(),
            frame: Default::default(),
            ime: Default::default(),
            input: Default::default(),
            lifecycle: Default::default(),
            renderer: Default::default(),
            services: Default::default(),
            surface: Default::default(),
            text: Default::default(),
            window: Default::default(),
        })
    }
}

/// Hands one host event to the module that owns it. Runs on `gpui-main`.
pub(crate) fn route(backend: &Rc<Backend>, event: HostEvent) {
    match event {
        HostEvent::Lifecycle(phase) => lifecycle::on_phase(backend, phase),
        HostEvent::SurfaceCreated(native) => surface::on_created(backend, native),
        HostEvent::SurfaceChanged {
            width,
            height,
            scale,
        } => surface::on_changed(backend, width, height, scale),
        HostEvent::SurfaceDestroyed(ack) => surface::on_destroyed(backend, ack),
        HostEvent::Motion(batch) => input::on_motion(backend, batch),
        HostEvent::Key(key) => input::on_key(backend, key),
        HostEvent::Ime(edit) => ime::on_edit(backend, edit),
        HostEvent::Insets(insets) => window::on_insets(backend, insets),
        HostEvent::Back => window::on_back(backend),
        HostEvent::Configuration(configuration) => {
            display::on_configuration(backend, &configuration);
            text::on_configuration(backend, &configuration);
            lifecycle::on_configuration(backend, &configuration);
        }
        HostEvent::TrimMemory(level) => services::on_trim_memory(backend, level),
        HostEvent::Thermal(thermal) => services::on_thermal(backend, thermal),
        HostEvent::OpenUrls(urls) => services::on_open_urls(backend, urls),
    }
}
