//! Opens the window when the renderer takes a surface, and keeps its size in step with it.
//!
//! The window listens to `surface` directly. `SurfaceNotice::Ready` is the first point where the
//! renderer's sprite atlas exists, so that is where a missing window opens.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use gpui::ForegroundExecutor;

use crate::{
    Backend,
    surface::{self, SurfaceNotice},
};

/// The reopen callback and whether a surface is still waiting for it.
#[derive(Default)]
pub(super) struct State {
    /// A surface is ready with no window, and the callback has not run for it yet.
    owed: Cell<bool>,
    /// A task to run the callback is already queued.
    scheduled: Cell<bool>,
    callback: RefCell<Option<Box<dyn FnMut()>>>,
}

/// Stores GPUI's reopen callback. If a surface is already waiting, the callback runs in a task,
/// because GPUI holds its app borrowed while it registers this.
pub(crate) fn set_reopen(
    backend: &Rc<Backend>,
    executor: &ForegroundExecutor,
    callback: Box<dyn FnMut()>,
) {
    let state = &backend.window.reopen;
    *state.callback.borrow_mut() = Some(callback);
    if !state.owed.get() || state.scheduled.replace(true) {
        return;
    }
    let backend = Rc::downgrade(backend);
    executor
        .spawn(async move {
            let Some(backend) = backend.upgrade() else {
                return;
            };
            backend.window.reopen.scheduled.set(false);
            fire(&backend);
        })
        .detach();
}

/// Starts following the surface. Call once, when the backend is built.
pub(crate) fn watch_surfaces(backend: &Rc<Backend>) {
    surface::subscribe(backend, on_notice);
}

/// Applies one surface change on `gpui-main`, with no surface state borrowed.
fn on_notice(backend: &Rc<Backend>, notice: SurfaceNotice) {
    let state = &backend.window.reopen;
    match notice {
        SurfaceNotice::Ready(size) => {
            super::on_surface_changed(backend, size.width, size.height, size.scale);
            state.owed.set(!backend.window.is_open());
            fire(backend);
        }
        SurfaceNotice::Resized(size) => {
            super::on_surface_changed(backend, size.width, size.height, size.scale);
        }
        SurfaceNotice::Lost => state.owed.set(false),
    }
}

/// Runs the callback if a surface is still waiting for a window. With no callback yet, the debt
/// stays so that [`set_reopen`] can pay it.
fn fire(backend: &Rc<Backend>) {
    let state = &backend.window.reopen;
    if backend.window.is_open() {
        state.owed.set(false);
        return;
    }
    if !state.owed.get() {
        return;
    }
    let Some(mut callback) = state.callback.borrow_mut().take() else {
        return;
    };
    state.owed.set(false);
    callback();
    let mut slot = state.callback.borrow_mut();
    if slot.is_none() {
        *slot = Some(callback);
    }
}
