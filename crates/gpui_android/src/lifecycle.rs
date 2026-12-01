//! App lifecycle phases and configuration changes. Lane a3-window owns this module.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use gpui::AppLifecyclePhase;

use crate::{Backend, HostConfiguration, window};

/// The current phase and GPUI's lifecycle callback.
///
/// The phase is `None` until an Activity reports one, which is how a process started by the
/// playback service looks.
#[derive(Default)]
pub(crate) struct State {
    phase: Cell<Option<AppLifecyclePhase>>,
    callback: RefCell<Option<Box<dyn FnMut(AppLifecyclePhase)>>>,
}

impl State {
    /// The last phase the Activity reported.
    pub(crate) fn phase(&self) -> Option<AppLifecyclePhase> {
        self.phase.get()
    }

    /// Whether the app is in front and receiving input.
    pub(crate) fn is_active(&self) -> bool {
        self.phase.get() == Some(AppLifecyclePhase::Active)
    }

    /// Whether any of the app is on screen.
    pub(crate) fn is_visible(&self) -> bool {
        matches!(
            self.phase.get(),
            Some(
                AppLifecyclePhase::Active
                    | AppLifecyclePhase::Inactive
                    | AppLifecyclePhase::Foreground
            )
        )
    }

    /// Stores GPUI's lifecycle callback.
    pub(crate) fn set_callback(&self, callback: Box<dyn FnMut(AppLifecyclePhase)>) {
        *self.callback.borrow_mut() = Some(callback);
    }
}

/// The Activity moved to a new phase. A repeat of the current phase does nothing.
pub(crate) fn on_phase(backend: &Rc<Backend>, phase: AppLifecyclePhase) {
    let state = &backend.lifecycle;
    if state.phase.replace(Some(phase)) == Some(phase) {
        return;
    }
    window::on_phase(backend);

    let Some(mut callback) = state.callback.borrow_mut().take() else {
        return;
    };
    callback(phase);
    let mut slot = state.callback.borrow_mut();
    if slot.is_none() {
        *slot = Some(callback);
    }
}

/// The configuration changed, as on rotation or a split-screen resize.
pub(crate) fn on_configuration(backend: &Rc<Backend>, configuration: &HostConfiguration) {
    window::on_configuration(backend, configuration);
}

#[cfg(all(test, feature = "fake-host"))]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{FakeHost, looper::Looper};

    fn backend() -> Rc<Backend> {
        let (host, _events) = FakeHost::new();
        Backend::new(host, Arc::new(Looper::default()))
    }

    #[test]
    fn a_process_with_no_activity_has_no_phase() {
        let backend = backend();
        assert_eq!(backend.lifecycle.phase(), None);
        assert!(!backend.lifecycle.is_active());
        assert!(!backend.lifecycle.is_visible());
    }

    #[test]
    fn phases_map_to_active_and_visible() {
        let backend = backend();
        for (phase, active, visible) in [
            (AppLifecyclePhase::Foreground, false, true),
            (AppLifecyclePhase::Active, true, true),
            (AppLifecyclePhase::Inactive, false, true),
            (AppLifecyclePhase::Background, false, false),
            (AppLifecyclePhase::Disconnected, false, false),
        ] {
            on_phase(&backend, phase);
            assert_eq!(backend.lifecycle.is_active(), active, "{phase:?}");
            assert_eq!(backend.lifecycle.is_visible(), visible, "{phase:?}");
        }
    }

    #[test]
    fn the_callback_sees_each_transition_once() {
        let backend = backend();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = seen.clone();
        backend
            .lifecycle
            .set_callback(Box::new(move |phase| log.borrow_mut().push(phase)));

        on_phase(&backend, AppLifecyclePhase::Foreground);
        on_phase(&backend, AppLifecyclePhase::Foreground);
        on_phase(&backend, AppLifecyclePhase::Active);

        assert_eq!(
            *seen.borrow(),
            [AppLifecyclePhase::Foreground, AppLifecyclePhase::Active]
        );
    }
}
