//! How `gpui-main` sleeps on its wake `eventfd`.
//!
//! On Android this is the thread's `ALooper`, so anything else registered there, such as the
//! `AChoreographer` frame clock, runs from the same wait. Elsewhere `poll(2)` stands in, so the
//! loop can be tested on x86.

use std::{
    io,
    os::fd::{FromRawFd as _, OwnedFd, RawFd},
};

#[cfg(target_os = "android")]
pub(super) use alooper::Poller;
#[cfg(not(target_os = "android"))]
pub(super) use fd_poll::Poller;

/// Creates the non-blocking `eventfd` that wakes the loop.
pub(super) fn eventfd() -> io::Result<OwnedFd> {
    // SAFETY: `eventfd` takes no pointers.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just created and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Makes `fd` readable. Safe from any thread, and wakes sent before a wait are not lost.
pub(super) fn signal(fd: RawFd) {
    let value = 1u64.to_ne_bytes();
    loop {
        // SAFETY: `value` is the 8 readable bytes an eventfd write requires.
        let written = unsafe { libc::write(fd, value.as_ptr().cast(), value.len()) };
        if written >= 0 {
            return;
        }
        let error = io::Error::last_os_error();
        match error.kind() {
            io::ErrorKind::Interrupted => {}
            // The counter is full, so a wake is already pending.
            io::ErrorKind::WouldBlock => return,
            _ => {
                log::error!("android: cannot wake gpui-main: {error}");
                return;
            }
        }
    }
}

/// Resets `fd`, consuming every wake sent so far.
fn drain(fd: RawFd) {
    let mut value = [0u8; 8];
    loop {
        // SAFETY: `value` is the 8 writable bytes an eventfd read requires.
        let read = unsafe { libc::read(fd, value.as_mut_ptr().cast(), value.len()) };
        if read >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return;
        }
    }
}

/// Waits for `fd` with `poll(2)` and consumes its wake. Without `block` it only checks.
fn wait_and_drain(fd: RawFd, block: bool) {
    let mut pollfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let timeout = match block {
        true => -1,
        false => 0,
    };
    // SAFETY: `pollfd` is one valid entry, matching the count of 1.
    let ready = unsafe { libc::poll(&mut pollfd, 1, timeout) };
    if ready > 0 && pollfd.revents & libc::POLLIN != 0 {
        drain(fd);
    }
}

#[cfg(target_os = "android")]
mod alooper {
    use std::{
        ffi::{c_int, c_void},
        os::fd::RawFd,
        ptr::{self, NonNull},
    };

    use ndk_sys::{
        ALOOPER_EVENT_INPUT, ALOOPER_POLL_CALLBACK, ALOOPER_POLL_ERROR, ALooper, ALooper_acquire,
        ALooper_addFd, ALooper_pollOnce, ALooper_prepare, ALooper_release, ALooper_removeFd,
    };

    use super::{drain, wait_and_drain};

    /// The calling thread's `ALooper` with the wake fd registered on it.
    pub(in super::super) struct Poller {
        looper: NonNull<ALooper>,
        fd: RawFd,
    }

    // SAFETY: the NDK documents acquire, release, addFd and removeFd as callable from any thread.
    // `poll` is only reached from `looper::run`, on the thread that built the `AndroidPlatform`,
    // which is `!Send`, so it runs on the thread this looper belongs to.
    unsafe impl Send for Poller {}
    // SAFETY: as above.
    unsafe impl Sync for Poller {}

    impl Poller {
        /// Prepares the calling thread's looper and registers `fd` with a callback, so this works
        /// however the looper was prepared.
        pub(in super::super) fn new(fd: RawFd) -> Self {
            // SAFETY: prepare returns the calling thread's looper, creating one if needed.
            let looper = unsafe { ALooper_prepare(0) };
            let looper = NonNull::new(looper).expect("cannot prepare the gpui-main looper");
            // SAFETY: `looper` is live, and this reference is released in `drop`.
            unsafe { ALooper_acquire(looper.as_ptr()) };
            // SAFETY: `looper` is live, `on_wake` needs no data, and `fd` outlives the
            // registration because `Looper` drops this poller before it closes the fd.
            let added = unsafe {
                ALooper_addFd(
                    looper.as_ptr(),
                    fd,
                    ALOOPER_POLL_CALLBACK,
                    ALOOPER_EVENT_INPUT as c_int,
                    Some(on_wake),
                    ptr::null_mut(),
                )
            };
            assert_eq!(added, 1, "cannot register the gpui-main wake fd");
            Self { looper, fd }
        }

        /// Runs ready looper callbacks, sleeping until one is ready when `block` is true.
        pub(in super::super) fn poll(&self, block: bool) {
            let timeout = match block {
                true => -1,
                false => 0,
            };
            // SAFETY: null out-pointers are allowed, and this runs on the looper's own thread.
            let result = unsafe {
                ALooper_pollOnce(timeout, ptr::null_mut(), ptr::null_mut(), ptr::null_mut())
            };
            if result == ALOOPER_POLL_ERROR {
                // Retrying at once would spin, so sleep on the wake fd alone.
                log::error!("android: ALooper_pollOnce failed");
                wait_and_drain(self.fd, block);
            }
        }
    }

    impl Drop for Poller {
        fn drop(&mut self) {
            // SAFETY: `looper` holds the reference taken in `new`, and `fd` is still open.
            unsafe {
                ALooper_removeFd(self.looper.as_ptr(), self.fd);
                ALooper_release(self.looper.as_ptr());
            }
        }
    }

    /// Consumes a wake. Returning 1 keeps the fd registered.
    unsafe extern "C" fn on_wake(fd: c_int, _events: c_int, _data: *mut c_void) -> c_int {
        drain(fd);
        1
    }
}

#[cfg(not(target_os = "android"))]
mod fd_poll {
    use std::os::fd::RawFd;

    use super::wait_and_drain;

    /// Sleeps on the wake fd with `poll(2)`, for tests on desktop Linux.
    pub(in super::super) struct Poller {
        fd: RawFd,
    }

    impl Poller {
        /// Wraps `fd`, which must outlive this poller.
        pub(in super::super) fn new(fd: RawFd) -> Self {
            Self { fd }
        }

        /// Consumes a wake, sleeping until one arrives when `block` is true.
        pub(in super::super) fn poll(&self, block: bool) {
            wait_and_drain(self.fd, block);
        }
    }
}
