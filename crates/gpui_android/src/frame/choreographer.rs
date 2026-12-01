//! The device's vsync clock.

use std::{
    cell::Cell,
    ffi::c_void,
    rc::{Rc, Weak},
    time::Duration,
};

use crate::Backend;

/// Posts one-shot `AChoreographer` callbacks on the calling thread's `ALooper`.
#[derive(Default)]
pub(super) struct Clock {
    warned: Cell<bool>,
}

impl Clock {
    /// Posts one callback. Returns false when this thread has no `ALooper`, in which case the
    /// next request tries again.
    pub(super) fn post(&self, backend: &Rc<Backend>, delay: Duration) -> bool {
        // SAFETY: takes no arguments, and returns null on a thread with no looper.
        let choreographer = unsafe { ndk_sys::AChoreographer_getInstance() };
        if choreographer.is_null() {
            if !self.warned.replace(true) {
                log::error!("frame: gpui-main has no ALooper, so no frame can be scheduled");
            }
            return false;
        }
        // The callback owns this weak reference and reclaims it in `on_frame`.
        let data = Rc::downgrade(backend)
            .into_raw()
            .cast_mut()
            .cast::<c_void>();
        let delay = u32::try_from(delay.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `choreographer` belongs to this thread, and `on_frame` runs on it, once.
        unsafe {
            match delay {
                0 => {
                    ndk_sys::AChoreographer_postFrameCallback64(choreographer, Some(on_frame), data)
                }
                delay => ndk_sys::AChoreographer_postFrameCallbackDelayed64(
                    choreographer,
                    Some(on_frame),
                    data,
                    delay,
                ),
            }
        }
        true
    }
}

/// Runs one vsync on `gpui-main`, unless the backend has gone.
///
/// # Safety
///
/// `data` must come from `Clock::post`, and this must run once, on the thread that posted it.
unsafe extern "C" fn on_frame(_frame_time_nanos: i64, data: *mut c_void) {
    // SAFETY: `post` leaked exactly this weak reference for this one callback.
    let backend = unsafe { Weak::from_raw(data.cast_const().cast::<Backend>()) };
    if let Some(backend) = backend.upgrade() {
        super::on_vsync(&backend);
    }
}
