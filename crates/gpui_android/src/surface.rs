//! The native surface's lifetime. Lane a2-surface owns this module.
//!
//! A surface moves through three phases. It is `Absent`, then `Pending` once Android has created
//! it, then `Ready` once it has a usable size and the renderer was offered it. Only `Ready` can
//! draw, so with no surface the app keeps running and frames simply do not happen.

use std::{cell::RefCell, rc::Rc, time::Duration};

use crate::{Backend, NativeSurface, SurfaceAck, frame, renderer};

/// Told about surface changes, on `gpui-main`, with no surface state borrowed.
type Listener = Box<dyn FnMut(&Rc<Backend>, SurfaceNotice)>;

/// The current surface and who wants to hear about it.
#[derive(Default)]
pub(crate) struct State {
    phase: RefCell<Phase>,
    listener: RefCell<Option<Listener>>,
}

/// Where the surface is in its lifetime.
#[derive(Default)]
enum Phase {
    /// No surface exists.
    #[default]
    Absent,
    /// A surface exists but has no usable size, so the GPU has not seen it.
    Pending(NativeSurface),
    /// A sized surface. `attached` is false while the renderer has failed to take it.
    Ready {
        native: NativeSurface,
        size: SurfaceSize,
        attached: bool,
    },
}

/// A surface's drawable size and density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceSize {
    /// Width in physical pixels.
    pub(crate) width: u32,
    /// Height in physical pixels.
    pub(crate) height: u32,
    /// Physical pixels per logical pixel.
    pub(crate) scale: f32,
}

/// What a surface listener hears.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SurfaceNotice {
    /// The renderer holds a surface of this size, so the window can open or resume.
    Ready(SurfaceSize),
    /// The attached surface changed size or density.
    Resized(SurfaceSize),
    /// The surface can no longer be drawn to.
    Lost,
}

/// Whether a frame can run now, from [`prepare`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Prepared {
    /// Draw. `force_render` is true when cached atlas references are stale.
    Ready { force_render: bool },
    /// The GPU is not usable yet, so try again after this long.
    Retry(Duration),
    /// There is nothing to draw to.
    Absent,
}

/// What a surface event still has to do once the phase is stored.
enum After {
    Nothing,
    Present { force_render: bool },
    Retry(Duration),
}

impl SurfaceSize {
    fn is_drawable(self) -> bool {
        self.width > 0 && self.height > 0 && self.scale > 0.0
    }

    fn same_pixels(self, other: Self) -> bool {
        self.width == other.width && self.height == other.height
    }
}

/// A surface now exists. It reaches the GPU when its first usable size arrives.
///
/// A host that skipped `SurfaceDestroyed` still gets the old surface released first.
pub(crate) fn on_created(backend: &Rc<Backend>, surface: NativeSurface) {
    if release(backend) {
        notify(backend, SurfaceNotice::Lost);
    }
    *backend.surface.phase.borrow_mut() = Phase::Pending(surface);
}

/// The surface changed size or density.
pub(crate) fn on_changed(backend: &Rc<Backend>, width: u32, height: u32, scale: f32) {
    let size = SurfaceSize {
        width,
        height,
        scale,
    };
    let phase = backend.surface.phase.take();
    let (phase, notice, after) = match phase {
        Phase::Absent => (Phase::Absent, None, After::Nothing),
        Phase::Pending(native) if !size.is_drawable() => {
            (Phase::Pending(native), None, After::Nothing)
        }
        Phase::Pending(native) => attach(backend, native, size),
        Phase::Ready { native, .. } if !size.is_drawable() => {
            renderer::detach(backend);
            (
                Phase::Pending(native),
                Some(SurfaceNotice::Lost),
                After::Nothing,
            )
        }
        Phase::Ready {
            native,
            size: old,
            attached,
        } if old == size => (
            Phase::Ready {
                native,
                size: old,
                attached,
            },
            None,
            After::Nothing,
        ),
        Phase::Ready {
            native,
            size: old,
            attached: true,
        } => {
            if !old.same_pixels(size) {
                renderer::resize(backend, size);
            }
            (
                Phase::Ready {
                    native,
                    size,
                    attached: true,
                },
                Some(SurfaceNotice::Resized(size)),
                After::Present {
                    force_render: false,
                },
            )
        }
        // The pending attach retry picks up the new size.
        Phase::Ready {
            native,
            attached: false,
            ..
        } => (
            Phase::Ready {
                native,
                size,
                attached: false,
            },
            None,
            After::Nothing,
        ),
    };
    *backend.surface.phase.borrow_mut() = phase;
    if let Some(notice) = notice {
        notify(backend, notice);
    }
    match after {
        After::Nothing => {}
        After::Present { force_render } => frame::present(backend, force_render),
        After::Retry(delay) => frame::retry_after(backend, delay),
    }
}

/// The surface is going away. The renderer lets go of it before the host is unblocked.
///
/// If releasing panics, unwinding drops the surface and then `ack`, so Android's UI thread is
/// never left waiting.
pub(crate) fn on_destroyed(backend: &Rc<Backend>, ack: SurfaceAck) {
    let released = release(backend);
    ack.complete();
    if released {
        notify(backend, SurfaceNotice::Lost);
    }
}

/// Registers the one surface listener, and replays `Ready` if a surface is already attached, so
/// a window opened late still learns about a surface that arrived first.
pub(crate) fn subscribe(
    backend: &Rc<Backend>,
    listener: impl FnMut(&Rc<Backend>, SurfaceNotice) + 'static,
) {
    *backend.surface.listener.borrow_mut() = Some(Box::new(listener));
    if let Some(size) = attached_size(backend) {
        notify(backend, SurfaceNotice::Ready(size));
    }
}

/// The attached surface's size, or `None` while nothing can be drawn.
pub(crate) fn attached_size(backend: &Rc<Backend>) -> Option<SurfaceSize> {
    match &*backend.surface.phase.borrow() {
        Phase::Ready {
            size,
            attached: true,
            ..
        } => Some(*size),
        _ => None,
    }
}

/// Whether a surface is sized, so a frame or an attach retry is worth scheduling.
pub(crate) fn is_drawable(backend: &Rc<Backend>) -> bool {
    matches!(&*backend.surface.phase.borrow(), Phase::Ready { .. })
}

/// Whether the renderer currently holds the surface.
pub(crate) fn is_attached(backend: &Rc<Backend>) -> bool {
    attached_size(backend).is_some()
}

/// Gets the GPU ready for a frame, retrying a failed attach or recovering a lost device.
pub(crate) fn prepare(backend: &Rc<Backend>) -> Prepared {
    let (prepared, notice) = {
        let mut phase = backend.surface.phase.borrow_mut();
        let Phase::Ready {
            native,
            size,
            attached,
        } = &mut *phase
        else {
            return Prepared::Absent;
        };
        if !*attached {
            match renderer::attach(backend, native, *size) {
                Ok(recovered) => {
                    *attached = true;
                    (
                        Prepared::Ready {
                            force_render: recovered,
                        },
                        Some(SurfaceNotice::Ready(*size)),
                    )
                }
                Err(error) => {
                    log::warn!("surface: cannot attach the renderer: {error:#}");
                    (Prepared::Retry(renderer::next_retry(backend)), None)
                }
            }
        } else if renderer::device_lost(backend) {
            match renderer::recover(backend, native) {
                Ok(()) => (Prepared::Ready { force_render: true }, None),
                Err(error) => {
                    log::warn!("surface: cannot recover the gpu device: {error:#}");
                    (Prepared::Retry(renderer::next_retry(backend)), None)
                }
            }
        } else {
            (
                Prepared::Ready {
                    force_render: false,
                },
                None,
            )
        }
    };
    if let Some(notice) = notice {
        notify(backend, notice);
    }
    prepared
}

/// Offers a sized surface to the renderer. A failure keeps the surface for a later retry.
fn attach(
    backend: &Rc<Backend>,
    native: NativeSurface,
    size: SurfaceSize,
) -> (Phase, Option<SurfaceNotice>, After) {
    match renderer::attach(backend, &native, size) {
        Ok(recovered) => (
            Phase::Ready {
                native,
                size,
                attached: true,
            },
            Some(SurfaceNotice::Ready(size)),
            After::Present {
                force_render: recovered,
            },
        ),
        Err(error) => {
            log::warn!("surface: cannot attach the renderer: {error:#}");
            (
                Phase::Ready {
                    native,
                    size,
                    attached: false,
                },
                None,
                After::Retry(renderer::next_retry(backend)),
            )
        }
    }
}

/// Takes the surface away from the renderer and drops our reference. Returns whether one existed.
fn release(backend: &Rc<Backend>) -> bool {
    match backend.surface.phase.take() {
        Phase::Absent => false,
        Phase::Pending(native) => {
            drop(native);
            true
        }
        Phase::Ready { native, .. } => {
            renderer::detach(backend);
            drop(native);
            true
        }
    }
}

/// Calls the listener with nothing borrowed, so it may read surface state or subscribe again.
fn notify(backend: &Rc<Backend>, notice: SurfaceNotice) {
    let Some(mut listener) = backend.surface.listener.borrow_mut().take() else {
        return;
    };
    listener(backend, notice);
    let mut slot = backend.surface.listener.borrow_mut();
    if slot.is_none() {
        *slot = Some(listener);
    }
}

#[cfg(all(test, feature = "fake-host"))]
mod tests {
    use std::{cell::RefCell, rc::Rc, thread, time::Duration};

    use super::*;
    use crate::{
        FakeSurface, SurfaceRelease,
        renderer::tests::{Call, Rig},
    };

    const SIZE: SurfaceSize = SurfaceSize {
        width: 1080,
        height: 2400,
        scale: 3.0,
    };

    fn changed(rig: &Rig, size: SurfaceSize) {
        rig.host.inject(crate::HostEvent::SurfaceChanged {
            width: size.width,
            height: size.height,
            scale: size.scale,
        });
        rig.pump();
    }

    fn created(rig: &Rig) -> FakeSurface {
        let surface = rig.host.create_surface();
        rig.pump();
        surface
    }

    fn ready(rig: &Rig) -> FakeSurface {
        let surface = created(rig);
        changed(rig, SIZE);
        surface
    }

    fn listen(rig: &Rig) -> Rc<RefCell<Vec<SurfaceNotice>>> {
        let heard = Rc::new(RefCell::new(Vec::new()));
        let sink = heard.clone();
        subscribe(&rig.backend, move |_, notice| {
            sink.borrow_mut().push(notice)
        });
        heard
    }

    #[test]
    fn created_surface_stays_off_the_gpu_until_sized() {
        let rig = Rig::new();
        let surface = created(&rig);
        assert!(!surface.is_released());
        assert!(!is_drawable(&rig.backend));
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn size_without_a_surface_is_ignored() {
        let rig = Rig::new();
        changed(&rig, SIZE);
        assert!(!is_drawable(&rig.backend));
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn first_usable_size_attaches() {
        let rig = Rig::new();
        let heard = listen(&rig);
        let surface = ready(&rig);
        assert!(!surface.is_released());
        assert_eq!(attached_size(&rig.backend), Some(SIZE));
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE)]);
        assert_eq!(*heard.borrow(), vec![SurfaceNotice::Ready(SIZE)]);
    }

    #[test]
    fn zero_size_keeps_a_pending_surface_off_the_gpu() {
        let rig = Rig::new();
        created(&rig);
        changed(&rig, SurfaceSize { width: 0, ..SIZE });
        changed(&rig, SurfaceSize { height: 0, ..SIZE });
        changed(&rig, SurfaceSize { scale: 0.0, ..SIZE });
        assert!(!is_drawable(&rig.backend));
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn new_size_resizes_and_a_repeat_does_nothing() {
        let rig = Rig::new();
        let heard = listen(&rig);
        ready(&rig);
        let rotated = SurfaceSize {
            width: 2400,
            height: 1080,
            ..SIZE
        };
        changed(&rig, rotated);
        changed(&rig, rotated);
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Resize(rotated)]);
        assert_eq!(
            *heard.borrow(),
            vec![SurfaceNotice::Ready(SIZE), SurfaceNotice::Resized(rotated)]
        );
    }

    #[test]
    fn density_change_notifies_without_reconfiguring() {
        let rig = Rig::new();
        let heard = listen(&rig);
        ready(&rig);
        let denser = SurfaceSize { scale: 2.0, ..SIZE };
        changed(&rig, denser);
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE)]);
        assert_eq!(attached_size(&rig.backend), Some(denser));
        assert_eq!(heard.borrow().last(), Some(&SurfaceNotice::Resized(denser)));
    }

    #[test]
    fn zero_size_detaches_and_a_later_size_reattaches() {
        let rig = Rig::new();
        let heard = listen(&rig);
        let surface = ready(&rig);
        changed(&rig, SurfaceSize { width: 0, ..SIZE });
        assert!(!surface.is_released());
        assert!(!is_drawable(&rig.backend));
        changed(&rig, SIZE);
        assert_eq!(
            rig.calls(),
            vec![Call::Attach(SIZE), Call::Detach, Call::Attach(SIZE)]
        );
        assert_eq!(
            *heard.borrow(),
            vec![
                SurfaceNotice::Ready(SIZE),
                SurfaceNotice::Lost,
                SurfaceNotice::Ready(SIZE)
            ]
        );
    }

    #[test]
    fn second_create_while_pending_drops_the_first() {
        let rig = Rig::new();
        let first = created(&rig);
        let second = created(&rig);
        assert!(first.is_released());
        assert!(!second.is_released());
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn second_create_while_ready_detaches_before_dropping() {
        let rig = Rig::new();
        let first = ready(&rig);
        rig.watch_release_during_detach(first.clone());
        let second = created(&rig);
        assert!(first.is_released());
        assert!(!second.is_released());
        assert!(!is_drawable(&rig.backend));
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Detach]);
        assert_eq!(rig.released_during_detach(), Some(false));
    }

    #[test]
    fn destroy_with_no_surface_still_acks() {
        let rig = Rig::new();
        let heard = listen(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        assert_eq!(
            wait.wait_timeout(Duration::ZERO),
            Some(SurfaceRelease::Completed)
        );
        assert!(rig.calls().is_empty());
        assert!(heard.borrow().is_empty());
    }

    #[test]
    fn destroy_while_pending_releases_and_acks() {
        let rig = Rig::new();
        let surface = created(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        assert!(surface.is_released());
        assert_eq!(
            wait.wait_timeout(Duration::ZERO),
            Some(SurfaceRelease::Completed)
        );
        assert!(rig.calls().is_empty());
    }

    #[test]
    fn destroy_while_ready_detaches_then_releases_then_acks() {
        let rig = Rig::new();
        let heard = listen(&rig);
        let surface = ready(&rig);
        rig.watch_release_during_detach(surface.clone());

        let wait = rig.host.destroy_surface();
        // A real host blocks here, so nothing is complete until the renderer has let go.
        let host = thread::spawn(move || {
            let release = wait.wait();
            (release, surface.is_released())
        });
        rig.pump();

        assert_eq!(
            host.join().expect("the host thread should not panic"),
            (SurfaceRelease::Completed, true)
        );
        assert_eq!(rig.released_during_detach(), Some(false));
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Detach]);
        assert!(!is_drawable(&rig.backend));
        assert_eq!(heard.borrow().last(), Some(&SurfaceNotice::Lost));
    }

    #[test]
    fn host_stays_blocked_until_the_event_is_handled() {
        let rig = Rig::new();
        let _surface = ready(&rig);
        let wait = rig.host.destroy_surface();
        assert_eq!(wait.wait_timeout(Duration::from_millis(5)), None);
        rig.pump();
        assert_eq!(
            wait.wait_timeout(Duration::ZERO),
            Some(SurfaceRelease::Completed)
        );
    }

    #[test]
    fn a_dead_backend_unblocks_the_host() {
        let rig = Rig::new();
        let wait = rig.host.destroy_surface();
        drop(rig);
        assert_eq!(
            wait.wait_timeout(Duration::from_secs(1)),
            Some(SurfaceRelease::Dropped)
        );
    }

    #[test]
    fn size_after_destroy_is_ignored() {
        let rig = Rig::new();
        ready(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        wait.wait();
        changed(&rig, SIZE);
        assert!(!is_drawable(&rig.backend));
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Detach]);
    }

    #[test]
    fn failed_attach_keeps_the_surface_and_retries() {
        let rig = Rig::new();
        let heard = listen(&rig);
        rig.script().attach_failures = 1;
        let surface = ready(&rig);

        assert!(!surface.is_released());
        assert!(is_drawable(&rig.backend));
        assert!(!is_attached(&rig.backend));
        assert!(heard.borrow().is_empty());

        assert_eq!(
            prepare(&rig.backend),
            Prepared::Ready {
                force_render: false
            }
        );
        assert!(is_attached(&rig.backend));
        assert_eq!(*heard.borrow(), vec![SurfaceNotice::Ready(SIZE)]);
    }

    #[test]
    fn size_during_a_failed_attach_is_used_by_the_retry() {
        let rig = Rig::new();
        rig.script().attach_failures = 1;
        ready(&rig);
        let rotated = SurfaceSize {
            width: 2400,
            height: 1080,
            ..SIZE
        };
        changed(&rig, rotated);
        prepare(&rig.backend);
        assert_eq!(attached_size(&rig.backend), Some(rotated));
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Attach(rotated)]);
    }

    #[test]
    fn destroy_during_a_failed_attach_releases_and_acks() {
        let rig = Rig::new();
        rig.script().attach_failures = 5;
        let surface = ready(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        assert!(surface.is_released());
        assert_eq!(
            wait.wait_timeout(Duration::ZERO),
            Some(SurfaceRelease::Completed)
        );
        assert_eq!(prepare(&rig.backend), Prepared::Absent);
    }

    #[test]
    fn prepare_without_a_sized_surface_is_absent() {
        let rig = Rig::new();
        assert_eq!(prepare(&rig.backend), Prepared::Absent);
        created(&rig);
        assert_eq!(prepare(&rig.backend), Prepared::Absent);
    }

    #[test]
    fn lost_device_recovers_and_forces_a_render() {
        let rig = Rig::new();
        ready(&rig);
        rig.script().lost = true;
        assert_eq!(
            prepare(&rig.backend),
            Prepared::Ready { force_render: true }
        );
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Recover]);
        assert!(!rig.script().lost);
    }

    #[test]
    fn failed_recovery_backs_off_then_succeeds() {
        let rig = Rig::new();
        ready(&rig);
        {
            let mut script = rig.script();
            script.lost = true;
            script.recover_failures = 2;
        }
        let Prepared::Retry(first) = prepare(&rig.backend) else {
            panic!("the first recovery should fail");
        };
        let Prepared::Retry(second) = prepare(&rig.backend) else {
            panic!("the second recovery should fail");
        };
        assert!(second > first);
        assert_eq!(
            prepare(&rig.backend),
            Prepared::Ready { force_render: true }
        );
    }

    #[test]
    fn device_lost_in_the_background_recovers_on_the_next_surface() {
        let rig = Rig::new();
        ready(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        wait.wait();
        rig.script().lost = true;

        ready(&rig);

        assert!(is_attached(&rig.backend));
        assert!(!rig.script().lost);
        assert!(
            rig.frame_demand().force_render,
            "stale atlas references need a full render"
        );
    }

    #[test]
    fn device_lost_with_no_surface_does_not_touch_the_gpu() {
        let rig = Rig::new();
        ready(&rig);
        let wait = rig.host.destroy_surface();
        rig.pump();
        wait.wait();
        rig.script().lost = true;
        assert_eq!(prepare(&rig.backend), Prepared::Absent);
        assert_eq!(rig.calls(), vec![Call::Attach(SIZE), Call::Detach]);
    }

    #[test]
    fn subscribing_late_replays_the_attached_surface() {
        let rig = Rig::new();
        ready(&rig);
        let heard = listen(&rig);
        assert_eq!(*heard.borrow(), vec![SurfaceNotice::Ready(SIZE)]);
    }

    #[test]
    fn subscribing_with_no_attached_surface_replays_nothing() {
        let rig = Rig::new();
        created(&rig);
        let heard = listen(&rig);
        assert!(heard.borrow().is_empty());
    }

    #[test]
    fn a_listener_can_read_surface_state() {
        let rig = Rig::new();
        let seen = Rc::new(RefCell::new(None));
        let sink = seen.clone();
        subscribe(&rig.backend, move |backend, _| {
            *sink.borrow_mut() = Some(attached_size(backend));
        });
        ready(&rig);
        assert_eq!(*seen.borrow(), Some(Some(SIZE)));
    }

    #[test]
    fn every_surface_is_released_across_many_fake_cycles() {
        let rig = Rig::new();
        for _ in 0..100 {
            let surface = ready(&rig);
            let wait = rig.host.destroy_surface();
            rig.pump();
            assert_eq!(
                wait.wait_timeout(Duration::ZERO),
                Some(SurfaceRelease::Completed)
            );
            assert!(surface.is_released());
        }
        let calls = rig.calls();
        assert_eq!(calls.len(), 200);
        assert!(
            calls
                .chunks(2)
                .all(|pair| pair == [Call::Attach(SIZE), Call::Detach])
        );
    }

    #[test]
    fn the_host_is_unblocked_before_listeners_run() {
        let rig = Rig::new();
        let surface = ready(&rig);
        let wait = rig.host.destroy_surface();
        let seen = Rc::new(RefCell::new(None));
        let sink = seen.clone();
        subscribe(&rig.backend, move |_, notice| {
            if notice == SurfaceNotice::Lost {
                *sink.borrow_mut() = Some(wait.wait_timeout(Duration::ZERO));
            }
        });
        rig.pump();
        assert!(surface.is_released());
        assert_eq!(*seen.borrow(), Some(Some(SurfaceRelease::Completed)));
    }
}
