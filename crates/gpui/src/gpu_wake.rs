//! Wakes the GPU ahead of a frame that is about to be drawn.
//!
//! A mobile GPU powers down within tens of milliseconds of going idle, and the first frame
//! submitted after that waits for it to come back up: several milliseconds by which that frame
//! then misses its deadline, at the start of nearly every animation a tap begins. A touch that
//! starts or lifts is when a frame is most likely to follow, so the window calls [`wake_gpu`]
//! then, and a renderer that can do something about it says how with [`set_gpu_wake`].

use std::sync::Mutex;

type Wake = Box<dyn Fn() + Send + Sync>;

static WAKE: Mutex<Option<Wake>> = Mutex::new(None);

/// Sets what [`wake_gpu`] does, replacing whatever was set before.
pub fn set_gpu_wake(wake: Option<Wake>) {
    *WAKE.lock().unwrap_or_else(|error| error.into_inner()) = wake;
}

/// Asks the renderer to wake the GPU, when it said how.
pub fn wake_gpu() {
    if let Some(wake) = WAKE
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .as_ref()
    {
        wake();
    }
}
