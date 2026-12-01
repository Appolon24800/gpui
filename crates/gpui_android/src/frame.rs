//! `AChoreographer` frame pacing. Lane a2-surface owns this module.
//!
//! A vsync callback is posted only while something wants a frame and a surface can show it, and
//! at most one is outstanding. An idle app posts nothing, so `gpui-main` can sleep through
//! screen-off playback. Demand that arrives with no surface is kept for the next one.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

use gpui::{FrameRequestSource, RequestFrameOptions};

use crate::{
    Backend,
    surface::{self, Prepared},
};

#[cfg(all(target_os = "android", not(feature = "fake-host")))]
mod choreographer;
#[cfg(all(target_os = "android", not(feature = "fake-host")))]
use choreographer::Clock;

/// How many failed presents in a row retry on the very next vsync.
const VSYNC_RETRIES: u32 = 3;

/// The wait after the first failed present beyond [`VSYNC_RETRIES`].
const RETRY_BASE: Duration = Duration::from_millis(16);

/// The longest wait between present retries while a surface keeps refusing frames.
const RETRY_CAP: Duration = Duration::from_secs(1);

/// GPUI's per-frame callback.
type FrameCallback = Box<dyn FnMut(RequestFrameOptions)>;

/// Frame requests, driven from vsync.
#[derive(Default)]
pub(crate) struct State {
    clock: Clock,
    callback: RefCell<Option<FrameCallback>>,
    demand: Cell<Demand>,
    /// A vsync callback is outstanding.
    posted: Cell<bool>,
    /// The outstanding callback was delayed, so it is not a true vsync signal.
    delayed: Cell<bool>,
    /// Consecutive frames that failed to reach the surface.
    failures: Cell<u32>,
    /// Bumped when the window closes, so a callback that was running is not put back.
    generation: Cell<u64>,
}

/// What the next frame has to do.
#[derive(Clone, Copy, Default)]
struct Demand {
    wanted: bool,
    force_render: bool,
    require_presentation: bool,
}

/// A clock the tests tick by hand, for builds with no choreographer.
#[cfg(not(all(target_os = "android", not(feature = "fake-host"))))]
#[derive(Default)]
struct Clock {
    posts: Cell<u32>,
    last_delay: Cell<Duration>,
}

#[cfg(not(all(target_os = "android", not(feature = "fake-host"))))]
impl Clock {
    fn post(&self, _backend: &Rc<Backend>, delay: Duration) -> bool {
        self.posts.set(self.posts.get() + 1);
        self.last_delay.set(delay);
        true
    }
}

impl Demand {
    fn merge(self, other: Self) -> Self {
        Self {
            wanted: self.wanted || other.wanted,
            force_render: self.force_render || other.force_render,
            require_presentation: self.require_presentation || other.require_presentation,
        }
    }
}

/// Stores GPUI's frame callback and starts any frame already waiting for it.
pub(crate) fn set_callback(backend: &Rc<Backend>, callback: FrameCallback) {
    *backend.frame.callback.borrow_mut() = Some(callback);
    arm(backend, retry_delay(backend.frame.failures.get()));
}

/// Drops GPUI's frame callback because its window closed. Demand is kept for the next window.
pub(crate) fn clear_callback(backend: &Rc<Backend>) {
    let state = &backend.frame;
    state.generation.set(state.generation.get().wrapping_add(1));
    let callback = state.callback.borrow_mut().take();
    drop(callback);
}

/// Asks for a frame at the next vsync. Calling this repeatedly still posts one callback.
pub(crate) fn schedule(backend: &Rc<Backend>) {
    request(
        backend,
        Demand {
            wanted: true,
            ..Demand::default()
        },
    );
}

/// The waker GPUI calls when the window is invalidated. It does not keep the backend alive.
pub(crate) fn waker(backend: &Rc<Backend>) -> Rc<dyn Fn()> {
    let backend = Rc::downgrade(backend);
    Rc::new(move || {
        if let Some(backend) = backend.upgrade() {
            schedule(&backend);
        }
    })
}

/// Asks for a frame that must reach the screen, because the surface is new or changed size.
pub(crate) fn present(backend: &Rc<Backend>, force_render: bool) {
    request(
        backend,
        Demand {
            wanted: true,
            force_render,
            require_presentation: true,
        },
    );
}

/// Asks for a frame after `delay`, for a GPU that is not usable yet.
pub(crate) fn retry_after(backend: &Rc<Backend>, delay: Duration) {
    add_demand(
        backend,
        Demand {
            wanted: true,
            force_render: false,
            require_presentation: true,
        },
    );
    arm(backend, delay);
}

/// Records how a draw went, asking for another frame if it did not reach the surface or if GPU
/// state was cleared under it.
pub(crate) fn note_draw(backend: &Rc<Backend>, drawn: bool, needs_redraw: bool) {
    let state = &backend.frame;
    match drawn {
        true => state.failures.set(0),
        false => {
            state.failures.set(state.failures.get().saturating_add(1));
            add_demand(
                backend,
                Demand {
                    wanted: true,
                    require_presentation: true,
                    ..Demand::default()
                },
            );
        }
    }
    if needs_redraw {
        add_demand(
            backend,
            Demand {
                wanted: true,
                force_render: true,
                require_presentation: true,
            },
        );
    }
    arm(backend, retry_delay(state.failures.get()));
}

/// Runs one vsync on `gpui-main`. Without demand or a surface it does nothing and posts nothing.
#[cfg_attr(
    feature = "fake-host",
    allow(dead_code, reason = "only tests tick the fake clock")
)]
pub(crate) fn on_vsync(backend: &Rc<Backend>) {
    let state = &backend.frame;
    state.posted.set(false);
    let signal_source = match state.delayed.take() {
        true => FrameRequestSource::LocalSchedule,
        false => FrameRequestSource::NativeCallback,
    };
    if !state.demand.get().wanted {
        return;
    }
    match surface::prepare(backend) {
        Prepared::Absent => return,
        Prepared::Retry(delay) => return arm(backend, delay),
        Prepared::Ready { force_render } => add_demand(
            backend,
            Demand {
                force_render,
                ..Demand::default()
            },
        ),
    }
    // Taken out while it runs, because it calls back into `schedule` and `note_draw`.
    let Some(mut callback) = state.callback.borrow_mut().take() else {
        return;
    };
    let demand = state.demand.take();
    let generation = state.generation.get();
    callback(RequestFrameOptions {
        require_presentation: demand.require_presentation,
        force_render: demand.force_render,
        signal_at: None,
        signal_source,
    });
    if state.generation.get() == generation {
        let mut slot = state.callback.borrow_mut();
        if slot.is_none() {
            *slot = Some(callback);
        }
    }
    arm(backend, retry_delay(state.failures.get()));
}

/// Adds demand and posts a vsync if one is needed.
fn request(backend: &Rc<Backend>, demand: Demand) {
    add_demand(backend, demand);
    arm(backend, retry_delay(backend.frame.failures.get()));
}

fn add_demand(backend: &Rc<Backend>, demand: Demand) {
    let state = &backend.frame;
    state.demand.set(state.demand.get().merge(demand));
}

/// Posts one vsync callback when there is demand and something can act on it.
///
/// An unattached surface counts even with no window, so a failed attach keeps retrying. While the
/// callback runs it is out of its slot, so nothing posts until `on_vsync` finishes.
fn arm(backend: &Rc<Backend>, delay: Duration) {
    let state = &backend.frame;
    if state.posted.get() || !state.demand.get().wanted || !surface::is_drawable(backend) {
        return;
    }
    if state.callback.borrow().is_none() && surface::is_attached(backend) {
        return;
    }
    let posted = state.clock.post(backend, delay);
    state.posted.set(posted);
    state.delayed.set(posted && !delay.is_zero());
}

/// How long to wait before the next frame after `failures` failed presents.
fn retry_delay(failures: u32) -> Duration {
    match failures.checked_sub(VSYNC_RETRIES) {
        None | Some(0) => Duration::ZERO,
        Some(extra) => RETRY_BASE
            .saturating_mul(1u32 << (extra - 1).min(10))
            .min(RETRY_CAP),
    }
}

#[cfg(all(test, feature = "fake-host"))]
pub(crate) mod tests {
    use std::{cell::RefCell, rc::Rc, time::Duration};

    use gpui::{FrameRequestSource, RequestFrameOptions};

    use super::*;
    use crate::{
        HostEvent, SurfaceRelease,
        renderer::tests::{Call, Rig},
    };

    /// A copy of the pending demand, for assertions.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct DemandView {
        pub(crate) wanted: bool,
        pub(crate) force_render: bool,
        pub(crate) require_presentation: bool,
    }

    pub(crate) fn demand(backend: &Rc<Backend>) -> DemandView {
        let demand = backend.frame.demand.get();
        DemandView {
            wanted: demand.wanted,
            force_render: demand.force_render,
            require_presentation: demand.require_presentation,
        }
    }

    fn posts(rig: &Rig) -> u32 {
        rig.backend.frame.clock.posts.get()
    }

    fn last_delay(rig: &Rig) -> Duration {
        rig.backend.frame.clock.last_delay.get()
    }

    fn surface(rig: &Rig) -> crate::FakeSurface {
        let surface = rig.host.create_surface();
        rig.host.inject(HostEvent::SurfaceChanged {
            width: 1080,
            height: 2400,
            scale: 3.0,
        });
        rig.pump();
        surface
    }

    fn destroy(rig: &Rig) {
        let wait = rig.host.destroy_surface();
        rig.pump();
        assert_eq!(
            wait.wait_timeout(Duration::ZERO),
            Some(SurfaceRelease::Completed)
        );
    }

    /// Installs a callback that records its options and draws like GPUI.
    fn window(rig: &Rig) -> Rc<RefCell<Vec<RequestFrameOptions>>> {
        let frames = Rc::new(RefCell::new(Vec::new()));
        let sink = frames.clone();
        let backend = rig.backend.clone();
        set_callback(
            &rig.backend,
            Box::new(move |options| {
                sink.borrow_mut().push(options);
                crate::renderer::draw(&backend, &gpui::Scene::default());
            }),
        );
        frames
    }

    /// A rig with a sized surface and a window whose first frame has run.
    fn settled() -> (Rig, Rc<RefCell<Vec<RequestFrameOptions>>>) {
        let rig = Rig::new();
        surface(&rig);
        let frames = window(&rig);
        on_vsync(&rig.backend);
        frames.borrow_mut().clear();
        (rig, frames)
    }

    #[test]
    fn idle_app_posts_nothing() {
        let (rig, frames) = settled();
        let before = posts(&rig);
        on_vsync(&rig.backend);
        assert_eq!(posts(&rig), before);
        assert!(frames.borrow().is_empty());
    }

    #[test]
    fn requests_coalesce_into_one_vsync() {
        let (rig, frames) = settled();
        let before = posts(&rig);
        schedule(&rig.backend);
        schedule(&rig.backend);
        waker(&rig.backend)();
        assert_eq!(posts(&rig), before + 1);
        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 1);
        assert_eq!(posts(&rig), before + 1);
    }

    #[test]
    fn frame_loop_stops_when_demand_stops() {
        let (rig, frames) = settled();
        schedule(&rig.backend);
        on_vsync(&rig.backend);
        let before = posts(&rig);
        on_vsync(&rig.backend);
        assert_eq!(posts(&rig), before);
        assert_eq!(frames.borrow().len(), 1);
    }

    #[test]
    fn a_frame_that_schedules_again_keeps_one_vsync_posted() {
        let rig = Rig::new();
        surface(&rig);
        let backend = rig.backend.clone();
        let remaining = Rc::new(RefCell::new(3));
        let count = remaining.clone();
        set_callback(
            &rig.backend,
            Box::new(move |_| {
                let mut left = count.borrow_mut();
                if *left > 0 {
                    *left -= 1;
                    schedule(&backend);
                    schedule(&backend);
                }
            }),
        );
        let start = posts(&rig);
        for frame in 1..=3 {
            on_vsync(&rig.backend);
            assert_eq!(posts(&rig), start + frame);
        }
        on_vsync(&rig.backend);
        assert_eq!(posts(&rig), start + 3);
        assert_eq!(*remaining.borrow(), 0);
    }

    #[test]
    fn no_surface_means_no_vsync_and_demand_waits() {
        let rig = Rig::new();
        let frames = window(&rig);
        schedule(&rig.backend);
        assert_eq!(posts(&rig), 0);
        assert!(demand(&rig.backend).wanted);

        surface(&rig);
        assert_eq!(posts(&rig), 1);
        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 1);
    }

    #[test]
    fn pending_surface_does_not_post() {
        let rig = Rig::new();
        window(&rig);
        rig.host.create_surface();
        rig.pump();
        schedule(&rig.backend);
        assert_eq!(posts(&rig), 0);
    }

    #[test]
    fn no_window_means_no_vsync_until_one_registers() {
        let rig = Rig::new();
        surface(&rig);
        assert_eq!(posts(&rig), 0);
        let frames = window(&rig);
        assert_eq!(posts(&rig), 1);
        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 1);
    }

    #[test]
    fn new_surface_requires_a_presentation() {
        let (rig, frames) = settled();
        destroy(&rig);
        surface(&rig);
        on_vsync(&rig.backend);
        let options = frames.borrow()[0];
        assert!(options.require_presentation);
        assert!(!options.force_render);
    }

    #[test]
    fn resize_requires_a_presentation() {
        let (rig, frames) = settled();
        rig.host.inject(HostEvent::SurfaceChanged {
            width: 2400,
            height: 1080,
            scale: 3.0,
        });
        rig.pump();
        on_vsync(&rig.backend);
        assert!(frames.borrow()[0].require_presentation);
    }

    #[test]
    fn repeated_size_requests_no_frame() {
        let (rig, frames) = settled();
        let before = posts(&rig);
        rig.host.inject(HostEvent::SurfaceChanged {
            width: 1080,
            height: 2400,
            scale: 3.0,
        });
        rig.pump();
        assert_eq!(posts(&rig), before);
        assert!(frames.borrow().is_empty());
    }

    #[test]
    fn vsync_after_destroy_does_not_draw_and_keeps_demand() {
        let (rig, frames) = settled();
        schedule(&rig.backend);
        destroy(&rig);
        let before = posts(&rig);
        on_vsync(&rig.backend);
        assert!(frames.borrow().is_empty());
        assert_eq!(posts(&rig), before);
        assert!(demand(&rig.backend).wanted);
    }

    #[test]
    fn a_stale_vsync_does_not_double_post_for_a_new_surface() {
        let (rig, frames) = settled();
        schedule(&rig.backend);
        destroy(&rig);
        surface(&rig);
        let before = posts(&rig);
        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 1);
        assert_eq!(posts(&rig), before);
    }

    #[test]
    fn no_surface_keeps_the_app_idle_across_requests() {
        let (rig, _frames) = settled();
        destroy(&rig);
        let before = posts(&rig);
        for _ in 0..10 {
            schedule(&rig.backend);
        }
        assert_eq!(posts(&rig), before);
    }

    #[test]
    fn failed_present_retries_with_a_presentation() {
        let (rig, frames) = settled();
        rig.script().draw_failures = 1;
        schedule(&rig.backend);
        on_vsync(&rig.backend);
        assert!(demand(&rig.backend).require_presentation);
        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 2);
        assert!(frames.borrow()[1].require_presentation);
        assert_eq!(rig.backend.frame.failures.get(), 0);
    }

    #[test]
    fn repeated_failed_presents_back_off() {
        let (rig, _frames) = settled();
        rig.script().draw_failures = 8;
        schedule(&rig.backend);
        let mut delays = Vec::new();
        for _ in 0..8 {
            on_vsync(&rig.backend);
            delays.push(last_delay(&rig));
        }
        assert_eq!(delays[0], Duration::ZERO);
        assert_eq!(delays[2], Duration::ZERO);
        assert_eq!(delays[3], RETRY_BASE);
        assert!(delays.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(delays[7] > delays[3]);
    }

    #[test]
    fn retry_delay_is_capped() {
        assert_eq!(retry_delay(0), Duration::ZERO);
        assert_eq!(retry_delay(VSYNC_RETRIES), Duration::ZERO);
        assert_eq!(retry_delay(VSYNC_RETRIES + 1), RETRY_BASE);
        assert_eq!(retry_delay(u32::MAX), RETRY_CAP);
    }

    #[test]
    fn delayed_frame_reports_a_local_signal() {
        let (rig, frames) = settled();
        rig.script().draw_failures = 4;
        schedule(&rig.backend);
        for _ in 0..5 {
            on_vsync(&rig.backend);
        }
        let frames = frames.borrow();
        assert_eq!(frames[0].signal_source, FrameRequestSource::NativeCallback);
        assert_eq!(frames[4].signal_source, FrameRequestSource::LocalSchedule);
    }

    #[test]
    fn cleared_gpu_state_forces_a_render() {
        let (rig, frames) = settled();
        rig.script().needs_redraw = true;
        schedule(&rig.backend);
        on_vsync(&rig.backend);
        on_vsync(&rig.backend);
        assert!(!frames.borrow()[0].force_render);
        assert!(frames.borrow()[1].force_render);
    }

    #[test]
    fn device_lost_during_a_draw_recovers_on_the_next_vsync() {
        let (rig, frames) = settled();
        let backend = rig.backend.clone();
        let script_rig = Rc::new(rig);
        let inner = script_rig.clone();
        let sink = frames.clone();
        set_callback(
            &backend,
            Box::new(move |options| {
                let first = sink.borrow().is_empty();
                sink.borrow_mut().push(options);
                if first {
                    inner.script().lost = true;
                }
                inner.draw();
            }),
        );
        schedule(&backend);
        on_vsync(&backend);
        on_vsync(&backend);
        assert!(script_rig.calls().contains(&Call::Recover));
        assert!(frames.borrow()[1].force_render);
    }

    #[test]
    fn failed_recovery_waits_and_skips_the_frame() {
        let (rig, frames) = settled();
        {
            let mut script = rig.script();
            script.lost = true;
            script.recover_failures = 1;
        }
        schedule(&rig.backend);
        on_vsync(&rig.backend);
        assert!(frames.borrow().is_empty());
        assert!(last_delay(&rig) >= Duration::from_millis(500));

        on_vsync(&rig.backend);
        assert_eq!(frames.borrow().len(), 1);
        assert!(frames.borrow()[0].force_render);
    }

    #[test]
    fn failed_attach_retries_without_a_window() {
        let rig = Rig::new();
        rig.script().attach_failures = 1;
        surface(&rig);
        assert_eq!(posts(&rig), 1);
        assert!(last_delay(&rig) >= Duration::from_millis(500));

        on_vsync(&rig.backend);
        assert!(surface::is_attached(&rig.backend));
        assert_eq!(posts(&rig), 1, "an attached surface with no window is idle");
    }

    #[test]
    fn forced_render_survives_a_vsync_with_no_window() {
        let rig = Rig::new();
        surface(&rig);
        rig.script().lost = true;
        retry_after(&rig.backend, Duration::ZERO);
        on_vsync(&rig.backend);
        assert!(demand(&rig.backend).force_render);

        let frames = window(&rig);
        on_vsync(&rig.backend);
        assert!(frames.borrow()[0].force_render);
    }

    #[test]
    fn dropped_backend_makes_the_waker_inert() {
        let rig = Rig::new();
        let wake = waker(&rig.backend);
        drop(rig);
        wake();
    }
}
