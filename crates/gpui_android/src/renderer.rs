//! `WgpuRenderer` setup and recovery. Lane a2-surface owns this module.
//!
//! Everything goes through [`Driver`], so the surface and frame state machines can be tested on
//! x86 without a GPU. On a device the driver is `gpu::WgpuDriver`.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use anyhow::Result;
use gpui::{GpuSpecs, PlatformAtlas, Scene};

use crate::{Backend, NativeSurface, frame, surface::SurfaceSize};

#[cfg(all(target_os = "android", not(feature = "fake-host")))]
mod gpu;

/// The wait before the first retry of a failed attach or device recovery.
const RETRY_BASE: Duration = Duration::from_millis(500);

/// The longest wait between retries. Recovery blocks `gpui-main`, so it must stay infrequent.
const RETRY_CAP: Duration = Duration::from_secs(5);

/// The GPU work the backend needs. Every method runs on `gpui-main`.
pub(crate) trait Driver {
    /// Starts drawing to `surface`, creating the device on first use and rebuilding it if lost.
    fn attach(&mut self, surface: &NativeSurface, size: SurfaceSize) -> Result<()>;
    /// Lets go of the current surface, waiting for GPU work on it, and keeps the device.
    fn detach(&mut self);
    /// Reconfigures the attached surface.
    fn resize(&mut self, size: SurfaceSize);
    /// Whether the GPU device was lost and needs [`Self::recover`].
    fn device_lost(&self) -> bool;
    /// Rebuilds a lost device against `surface`.
    fn recover(&mut self, surface: &NativeSurface) -> Result<()>;
    /// Draws and presents a scene. Returns false when no frame reached the surface.
    fn draw(&mut self, scene: &Scene) -> bool;
    /// Whether cached GPU state was cleared, which clears this flag.
    fn take_needs_redraw(&mut self) -> bool;
    /// The glyph and image atlas, once a device exists. It survives surface and device changes.
    fn sprite_atlas(&self) -> Option<Arc<dyn PlatformAtlas>>;
    /// The GPU's description, once a device exists.
    fn gpu_specs(&self) -> Option<GpuSpecs>;
    /// Switches between an opaque and a transparent surface.
    fn set_transparent(&mut self, transparent: bool);
    /// Frees offscreen targets no recent frame has used.
    fn release_idle(&mut self);
}

/// The renderer, created on the first sized surface.
pub(crate) struct State {
    driver: RefCell<Box<dyn Driver>>,
    failures: Cell<u32>,
}

/// Accepts everything and draws nothing, for a desktop build where surfaces are fake.
#[cfg(not(all(target_os = "android", not(feature = "fake-host"))))]
struct NoGpu;

impl Default for State {
    fn default() -> Self {
        Self {
            driver: RefCell::new(default_driver()),
            failures: Cell::new(0),
        }
    }
}

#[cfg(not(all(target_os = "android", not(feature = "fake-host"))))]
impl Driver for NoGpu {
    fn attach(&mut self, _surface: &NativeSurface, _size: SurfaceSize) -> Result<()> {
        Ok(())
    }

    fn detach(&mut self) {}

    fn resize(&mut self, _size: SurfaceSize) {}

    fn device_lost(&self) -> bool {
        false
    }

    fn recover(&mut self, _surface: &NativeSurface) -> Result<()> {
        Ok(())
    }

    fn draw(&mut self, _scene: &Scene) -> bool {
        true
    }

    fn take_needs_redraw(&mut self) -> bool {
        false
    }

    fn sprite_atlas(&self) -> Option<Arc<dyn PlatformAtlas>> {
        None
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        None
    }

    fn set_transparent(&mut self, _transparent: bool) {}

    fn release_idle(&mut self) {}
}

/// Starts drawing to `surface`. Returns true when this rebuilt a lost device, because cached atlas
/// references are then stale.
pub(crate) fn attach(
    backend: &Rc<Backend>,
    surface: &NativeSurface,
    size: SurfaceSize,
) -> Result<bool> {
    let mut driver = backend.renderer.driver.borrow_mut();
    let recovered = driver.device_lost();
    driver.attach(surface, size)?;
    backend.renderer.failures.set(0);
    Ok(recovered)
}

/// Lets go of the current surface. Returns only when the GPU no longer uses it.
pub(crate) fn detach(backend: &Rc<Backend>) {
    backend.renderer.driver.borrow_mut().detach();
}

/// Reconfigures the attached surface.
pub(crate) fn resize(backend: &Rc<Backend>, size: SurfaceSize) {
    backend.renderer.driver.borrow_mut().resize(size);
}

/// Whether the GPU device was lost.
pub(crate) fn device_lost(backend: &Rc<Backend>) -> bool {
    backend.renderer.driver.borrow().device_lost()
}

/// Rebuilds a lost device against the current surface.
pub(crate) fn recover(backend: &Rc<Backend>, surface: &NativeSurface) -> Result<()> {
    backend.renderer.driver.borrow_mut().recover(surface)?;
    backend.renderer.failures.set(0);
    Ok(())
}

/// Counts a failed attach or recovery and returns how long to wait before the next one.
pub(crate) fn next_retry(backend: &Rc<Backend>) -> Duration {
    let failures = backend.renderer.failures.get();
    backend.renderer.failures.set(failures.saturating_add(1));
    RETRY_BASE
        .saturating_mul(1u32 << failures.min(8))
        .min(RETRY_CAP)
}

/// Draws a scene. With no attached surface this is a no-op.
pub(crate) fn draw(backend: &Rc<Backend>, scene: &Scene) {
    if !crate::surface::is_attached(backend) {
        return;
    }
    let (drawn, needs_redraw) = {
        let mut driver = backend.renderer.driver.borrow_mut();
        let drawn = driver.draw(scene);
        let cleared = driver.take_needs_redraw();
        (drawn, cleared || driver.device_lost())
    };
    frame::note_draw(backend, drawn, needs_redraw);
}

/// The sprite atlas, which exists once a surface has been attached.
pub(crate) fn sprite_atlas(backend: &Rc<Backend>) -> Option<Arc<dyn PlatformAtlas>> {
    backend.renderer.driver.borrow().sprite_atlas()
}

/// The GPU's description, once a device exists.
pub(crate) fn gpu_specs(backend: &Rc<Backend>) -> Option<GpuSpecs> {
    backend.renderer.driver.borrow().gpu_specs()
}

/// Always false. Phone panels rotate and often have no RGB stripe, so LCD text would fringe.
pub(crate) fn is_subpixel_rendering_supported() -> bool {
    false
}

/// Switches between an opaque and a transparent surface.
pub(crate) fn set_transparent(backend: &Rc<Backend>, transparent: bool) {
    backend
        .renderer
        .driver
        .borrow_mut()
        .set_transparent(transparent);
}

/// Frees offscreen targets no recent frame has used.
pub(crate) fn release_idle_gpu_memory(backend: &Rc<Backend>) {
    backend.renderer.driver.borrow_mut().release_idle();
}

/// The real renderer on a device, and one that draws nothing elsewhere.
fn default_driver() -> Box<dyn Driver> {
    #[cfg(all(target_os = "android", not(feature = "fake-host")))]
    {
        Box::<gpu::WgpuDriver>::default()
    }
    #[cfg(not(all(target_os = "android", not(feature = "fake-host"))))]
    {
        Box::new(NoGpu)
    }
}

#[cfg(all(test, feature = "fake-host"))]
pub(crate) mod tests {
    use std::{
        cell::{RefCell, RefMut},
        rc::Rc,
        sync::Arc,
    };

    use anyhow::{Result, anyhow};
    use gpui::{GpuSpecs, PlatformAtlas, Scene};

    use super::{Driver, draw};
    use crate::{
        Backend, FakeHost, FakeSurface, HostEvents, NativeSurface, frame, looper::Looper, route,
        surface::SurfaceSize,
    };

    /// One thing the backend asked the GPU to do.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Call {
        Attach(SurfaceSize),
        Detach,
        Resize(SurfaceSize),
        Recover,
        Draw,
    }

    /// What the scripted GPU has seen and how it will fail.
    pub(crate) struct Script {
        pub(crate) calls: Vec<Call>,
        pub(crate) attach_failures: u32,
        pub(crate) recover_failures: u32,
        pub(crate) lost: bool,
        pub(crate) draw_failures: u32,
        pub(crate) needs_redraw: bool,
        watched: Option<FakeSurface>,
        released_during_detach: Option<bool>,
    }

    /// A GPU that follows a [`Script`].
    struct ScriptedDriver(Rc<RefCell<Script>>);

    /// A backend on a fake host and a scripted GPU.
    pub(crate) struct Rig {
        pub(crate) host: Arc<FakeHost>,
        pub(crate) backend: Rc<Backend>,
        events: HostEvents,
        script: Rc<RefCell<Script>>,
    }

    impl Rig {
        pub(crate) fn new() -> Self {
            let (host, events) = FakeHost::new();
            let backend = Backend::new(host.clone(), Arc::new(Looper::default()));
            let script = Rc::new(RefCell::new(Script {
                calls: Vec::new(),
                attach_failures: 0,
                recover_failures: 0,
                lost: false,
                draw_failures: 0,
                needs_redraw: false,
                watched: None,
                released_during_detach: None,
            }));
            *backend.renderer.driver.borrow_mut() = Box::new(ScriptedDriver(script.clone()));
            Self {
                host,
                backend,
                events,
                script,
            }
        }

        /// Routes every queued host event, as the main loop would.
        pub(crate) fn pump(&self) {
            while let Some(event) = self.events.try_recv() {
                route(&self.backend, event);
            }
        }

        pub(crate) fn script(&self) -> RefMut<'_, Script> {
            self.script.borrow_mut()
        }

        pub(crate) fn calls(&self) -> Vec<Call> {
            self.script.borrow().calls.clone()
        }

        /// Records whether `surface` was already released at the next detach.
        pub(crate) fn watch_release_during_detach(&self, surface: FakeSurface) {
            self.script.borrow_mut().watched = Some(surface);
        }

        pub(crate) fn released_during_detach(&self) -> Option<bool> {
            self.script.borrow().released_during_detach
        }

        pub(crate) fn frame_demand(&self) -> frame::tests::DemandView {
            frame::tests::demand(&self.backend)
        }

        /// Draws an empty scene, as GPUI does from inside a frame callback.
        pub(crate) fn draw(&self) {
            draw(&self.backend, &Scene::default());
        }
    }

    impl Driver for ScriptedDriver {
        fn attach(&mut self, _surface: &NativeSurface, size: SurfaceSize) -> Result<()> {
            let mut script = self.0.borrow_mut();
            script.calls.push(Call::Attach(size));
            if script.attach_failures > 0 {
                script.attach_failures -= 1;
                return Err(anyhow!("scripted attach failure"));
            }
            script.lost = false;
            Ok(())
        }

        fn detach(&mut self) {
            let mut script = self.0.borrow_mut();
            script.calls.push(Call::Detach);
            if let Some(watched) = script.watched.take() {
                script.released_during_detach = Some(watched.is_released());
            }
        }

        fn resize(&mut self, size: SurfaceSize) {
            self.0.borrow_mut().calls.push(Call::Resize(size));
        }

        fn device_lost(&self) -> bool {
            self.0.borrow().lost
        }

        fn recover(&mut self, _surface: &NativeSurface) -> Result<()> {
            let mut script = self.0.borrow_mut();
            script.calls.push(Call::Recover);
            if script.recover_failures > 0 {
                script.recover_failures -= 1;
                return Err(anyhow!("scripted recovery failure"));
            }
            script.lost = false;
            Ok(())
        }

        fn draw(&mut self, _scene: &Scene) -> bool {
            let mut script = self.0.borrow_mut();
            script.calls.push(Call::Draw);
            if script.draw_failures > 0 {
                script.draw_failures -= 1;
                return false;
            }
            true
        }

        fn take_needs_redraw(&mut self) -> bool {
            std::mem::take(&mut self.0.borrow_mut().needs_redraw)
        }

        fn sprite_atlas(&self) -> Option<Arc<dyn PlatformAtlas>> {
            None
        }

        fn gpu_specs(&self) -> Option<GpuSpecs> {
            None
        }

        fn set_transparent(&mut self, _transparent: bool) {}

        fn release_idle(&mut self) {}
    }

    #[test]
    fn draw_with_no_surface_never_reaches_the_gpu() {
        let rig = Rig::new();
        rig.draw();
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn draw_during_a_failed_attach_never_reaches_the_gpu() {
        let rig = Rig::new();
        rig.script().attach_failures = 1;
        rig.host.create_surface();
        rig.host.inject(crate::HostEvent::SurfaceChanged {
            width: 10,
            height: 10,
            scale: 1.0,
        });
        rig.pump();
        rig.draw();
        assert!(!rig.calls().contains(&Call::Draw));
    }

    #[test]
    fn retry_delay_grows_to_a_cap() {
        let rig = Rig::new();
        let delays: Vec<_> = (0..12).map(|_| super::next_retry(&rig.backend)).collect();
        assert_eq!(delays[0], super::RETRY_BASE);
        assert!(delays.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(delays[11], super::RETRY_CAP);
    }

    #[test]
    fn subpixel_text_is_off() {
        assert!(!super::is_subpixel_rendering_supported());
    }
}
