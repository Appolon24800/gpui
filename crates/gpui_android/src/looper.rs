//! The `gpui-main` loop.
//!
//! The thread sleeps in its `ALooper` on an `eventfd`, with no timeout, so an idle app uses no CPU
//! while music plays with the screen off. Off Android, `poll(2)` stands in for `ALooper`.

mod poller;

use std::{
    os::fd::{AsRawFd as _, OwnedFd},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(test)]
use std::sync::atomic::AtomicU64;

use gpui::profiler;

use self::poller::Poller;
use crate::{Backend, HostEvents, dispatcher::MainTasks, route};

/// Parks `gpui-main` until there is work or the app quits.
///
/// Create this on `gpui-main`, because it prepares that thread's `ALooper`. Doing so before the
/// app launches means a frame clock can attach during launch.
pub(crate) struct Looper {
    /// Declared before `wake_fd`, so the fd is unregistered before it closes.
    poller: Poller,
    wake_fd: OwnedFd,
    quit: AtomicBool,
    /// How many times the loop has gone to sleep.
    #[cfg(test)]
    sleeps: AtomicU64,
}

impl Default for Looper {
    fn default() -> Self {
        let wake_fd = poller::eventfd().expect("cannot create the gpui-main wake eventfd");
        Self {
            poller: Poller::new(wake_fd.as_raw_fd()),
            wake_fd,
            quit: AtomicBool::new(false),
            #[cfg(test)]
            sleeps: AtomicU64::new(0),
        }
    }
}

impl Looper {
    /// Wakes the loop. Safe from any thread, and a wake sent while it is busy is not lost.
    pub(crate) fn wake(&self) {
        poller::signal(self.wake_fd.as_raw_fd());
    }

    /// Makes the loop return once its current task finishes.
    pub(crate) fn quit(&self) {
        self.quit.store(true, Ordering::Release);
        self.wake();
    }

    fn should_quit(&self) -> bool {
        self.quit.load(Ordering::Acquire)
    }

    /// Serves the `ALooper`, sleeping until the next wake when `block` is true.
    fn poll(&self, block: bool) {
        #[cfg(test)]
        if block {
            self.sleeps.fetch_add(1, Ordering::SeqCst);
        }
        self.poller.poll(block);
    }
}

/// Runs host events and main-thread tasks until the app quits.
///
/// Host events are drained before every task, so a `SurfaceDestroyed` waits behind one task at
/// most. The `ALooper` is served after every task too, so a busy queue cannot starve the frame
/// clock. Dropping `events` on return releases any ack still queued.
pub(crate) fn run(backend: &Rc<Backend>, main: MainTasks, events: Option<HostEvents>) {
    let looper: Arc<Looper> = backend.looper.clone();
    if let Some(events) = &events {
        let waker = looper.clone();
        events.set_waker(move || waker.wake());
    }

    while !looper.should_quit() {
        let mut busy = false;
        if let Some(events) = &events {
            while !looper.should_quit()
                && let Some(event) = events.try_recv()
            {
                route(backend, event);
                busy = true;
            }
        }
        if looper.should_quit() {
            break;
        }
        if let Some(runnable) = main.try_pop() {
            let metadata = runnable.metadata();
            profiler::update_running_task(metadata.spawned, metadata.location);
            runnable.run();
            profiler::save_task_timing();
            busy = true;
        }
        // A wake sent after the checks above leaves the fd readable, so this cannot miss it.
        looper.poll(!busy);
    }
}

#[cfg(all(test, feature = "fake-host"))]
mod tests {
    use std::{
        sync::{
            Mutex,
            atomic::AtomicUsize,
            mpsc::{self, Receiver},
        },
        thread::{self, JoinHandle},
        time::{Duration, Instant},
    };

    use gpui::{PlatformDispatcher as _, Priority};

    use super::*;
    use crate::{
        FakeHost, HostPort, SurfaceRelease,
        dispatcher::{AndroidDispatcher, tests::task},
    };

    /// Long enough for a loaded VM, and only reached when a test is failing.
    const PATIENCE: Duration = Duration::from_secs(20);

    /// A loop running on its own `gpui-main` thread.
    struct RunningLoop {
        dispatcher: Arc<AndroidDispatcher>,
        looper: Arc<Looper>,
        host: Arc<FakeHost>,
        thread: JoinHandle<()>,
    }

    impl RunningLoop {
        fn start() -> Self {
            let (gate, opened) = mpsc::channel();
            gate.send(()).unwrap();
            Self::start_after(opened)
        }

        /// Builds the loop's thread, which enters the loop once `gate` receives.
        fn start_after(gate: Receiver<()>) -> Self {
            let (host, events) = FakeHost::new();
            let port: Arc<dyn HostPort> = host.clone();
            let (ready, started) = mpsc::channel();
            let thread = thread::Builder::new()
                .name("gpui-main".to_owned())
                .spawn(move || {
                    let looper = Arc::new(Looper::default());
                    let (dispatcher, main) = AndroidDispatcher::new(looper.clone());
                    ready.send((Arc::new(dispatcher), looper.clone())).unwrap();
                    gate.recv().unwrap();
                    run(&Backend::new(port, looper), main, Some(events));
                })
                .unwrap();
            let (dispatcher, looper) = started.recv_timeout(PATIENCE).unwrap();
            Self {
                dispatcher,
                looper,
                host,
                thread,
            }
        }

        /// Runs `f` on `gpui-main` and returns its result.
        fn on_main<T: Send + 'static>(&self, f: impl FnOnce() -> T + Send + 'static) -> T {
            let (done, result) = mpsc::channel();
            self.dispatcher
                .dispatch_on_main_thread(task(move || done.send(f()).unwrap()), Priority::Medium);
            result.recv_timeout(PATIENCE).unwrap()
        }

        /// Blocks `gpui-main` inside a task until the returned sender fires.
        fn hold_main(&self) -> mpsc::Sender<()> {
            let (release, released) = mpsc::channel::<()>();
            let (held, holding) = mpsc::channel();
            self.dispatcher.dispatch_on_main_thread(
                task(move || {
                    held.send(()).unwrap();
                    released.recv_timeout(PATIENCE).ok();
                }),
                Priority::High,
            );
            holding.recv_timeout(PATIENCE).unwrap();
            release
        }

        fn finish(self) {
            self.looper.quit();
            join(self.thread);
        }
    }

    /// Joins a thread, failing rather than hanging the suite.
    fn join(thread: JoinHandle<()>) {
        let deadline = Instant::now() + PATIENCE;
        while !thread.is_finished() {
            assert!(Instant::now() < deadline, "the loop did not exit");
            thread::sleep(Duration::from_millis(1));
        }
        thread.join().unwrap();
    }

    /// CPU time the calling thread has used.
    fn thread_cpu_time() -> Duration {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid out-pointer.
        let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
        assert_eq!(result, 0);
        Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
    }

    #[test]
    fn idle_threads_stay_asleep() {
        let running = RunningLoop::start();
        // A far-off timer must not make the timer thread tick.
        running
            .dispatcher
            .dispatch_after(Duration::from_secs(3600), task(|| {}));
        let before = running.on_main(thread_cpu_time);
        thread::sleep(Duration::from_millis(100));

        let sleeps = running.looper.sleeps.load(Ordering::SeqCst);
        let wakeups = running.dispatcher.thread_wakeups();
        thread::sleep(Duration::from_millis(500));
        assert_eq!(running.looper.sleeps.load(Ordering::SeqCst), sleeps);
        assert_eq!(running.dispatcher.thread_wakeups(), wakeups);

        let used = running.on_main(thread_cpu_time) - before;
        assert!(used < Duration::from_millis(50), "idle loop used {used:?}");
        running.finish();
    }

    #[test]
    fn another_thread_wakes_a_sleeping_loop() {
        let running = RunningLoop::start();
        running.on_main(|| {});
        thread::sleep(Duration::from_millis(50));

        let dispatcher = running.dispatcher.clone();
        let (done, ran) = mpsc::channel();
        thread::spawn(move || {
            dispatcher.dispatch_on_main_thread(
                task(move || {
                    done.send(thread::current().name().map(str::to_owned))
                        .unwrap()
                }),
                Priority::Medium,
            );
        });
        let name = ran.recv_timeout(PATIENCE).unwrap();
        assert_eq!(name.as_deref(), Some("gpui-main"));
        running.finish();
    }

    #[test]
    fn host_event_wakes_a_sleeping_loop() {
        let running = RunningLoop::start();
        running.on_main(|| {});
        thread::sleep(Duration::from_millis(50));

        let host = running.host.clone();
        let wait = thread::spawn(move || host.destroy_surface())
            .join()
            .unwrap();
        assert!(wait.wait_timeout(PATIENCE).is_some());
        running.finish();
    }

    #[test]
    fn wake_sent_before_the_loop_starts_is_kept() {
        let (gate, opened) = mpsc::channel();
        let running = RunningLoop::start_after(opened);
        let (done, ran) = mpsc::channel();
        running
            .dispatcher
            .dispatch_on_main_thread(task(move || done.send(()).unwrap()), Priority::Medium);
        gate.send(()).unwrap();
        ran.recv_timeout(PATIENCE).unwrap();
        running.finish();
    }

    #[test]
    fn no_wake_is_lost_across_threads_under_load() {
        const PRODUCERS: usize = 4;
        const TASKS: usize = 2_500;

        let running = RunningLoop::start();
        let seen = Arc::new(Mutex::new(vec![Vec::new(); PRODUCERS]));
        let finished = Arc::new(AtomicUsize::new(0));
        let producers = (0..PRODUCERS)
            .map(|producer| {
                let dispatcher = running.dispatcher.clone();
                let seen = seen.clone();
                let finished = finished.clone();
                thread::spawn(move || {
                    for index in 0..TASKS {
                        let seen = seen.clone();
                        let finished = finished.clone();
                        dispatcher.dispatch_on_main_thread(
                            task(move || {
                                seen.lock().unwrap()[producer].push(index);
                                finished.fetch_add(1, Ordering::SeqCst);
                            }),
                            Priority::Medium,
                        );
                        // Let the loop drain and go back to sleep between bursts.
                        if index % 97 == 0 {
                            thread::sleep(Duration::from_micros(200));
                        }
                    }
                })
            })
            .collect::<Vec<_>>();
        for producer in producers {
            producer.join().unwrap();
        }

        let deadline = Instant::now() + PATIENCE;
        while finished.load(Ordering::SeqCst) < PRODUCERS * TASKS {
            assert!(Instant::now() < deadline, "a wake was lost");
            thread::sleep(Duration::from_millis(1));
        }
        for order in seen.lock().unwrap().iter() {
            assert_eq!(*order, (0..TASKS).collect::<Vec<_>>());
        }
        running.finish();
    }

    #[test]
    fn surface_destroyed_waits_behind_one_task_at_most() {
        let running = RunningLoop::start();
        let release = running.hold_main();

        let wait = running.host.destroy_surface();
        let (done, released_first) = mpsc::channel();
        running.dispatcher.dispatch_on_main_thread(
            task(move || {
                done.send(wait.wait_timeout(Duration::ZERO)).unwrap();
            }),
            Priority::High,
        );
        release.send(()).unwrap();

        let released = released_first.recv_timeout(PATIENCE).unwrap();
        assert!(released.is_some(), "the task ran before the host event");
        running.finish();
    }

    #[test]
    fn main_thread_high_priority_overtakes_a_low_backlog() {
        let running = RunningLoop::start();
        let release = running.hold_main();
        let order = Arc::new(Mutex::new(Vec::new()));
        for _ in 0..200 {
            let order = order.clone();
            running.dispatcher.dispatch_on_main_thread(
                task(move || order.lock().unwrap().push(Priority::Low)),
                Priority::Low,
            );
        }
        let recorder = order.clone();
        running.dispatcher.dispatch_on_main_thread(
            task(move || recorder.lock().unwrap().push(Priority::High)),
            Priority::High,
        );
        release.send(()).unwrap();
        running.on_main(|| {});
        let deadline = Instant::now() + PATIENCE;
        while order.lock().unwrap().len() < 201 {
            assert!(Instant::now() < deadline, "tasks did not finish");
            thread::sleep(Duration::from_millis(1));
        }

        let order = order.lock().unwrap();
        let position = order.iter().position(|p| *p == Priority::High).unwrap();
        assert!(position < 10, "high priority ran at position {position}");
        running.finish();
    }

    #[test]
    fn quit_from_a_task_ends_the_loop() {
        let running = RunningLoop::start();
        let looper = running.looper.clone();
        running
            .dispatcher
            .dispatch_on_main_thread(task(move || looper.quit()), Priority::Medium);
        join(running.thread);
    }

    #[test]
    fn quit_under_load_exits_and_releases_host_acks() {
        let running = RunningLoop::start();
        let stop = Arc::new(AtomicBool::new(false));
        let producers = (0..3)
            .map(|_| {
                let dispatcher = running.dispatcher.clone();
                let stop = stop.clone();
                thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        dispatcher.dispatch_on_main_thread(task(|| {}), Priority::Medium);
                        dispatcher.dispatch(task(|| {}), Priority::Low);
                    }
                })
            })
            .collect::<Vec<_>>();
        thread::sleep(Duration::from_millis(100));

        running.looper.quit();
        join(running.thread);

        // Sends after the loop ended must neither panic nor block the host.
        let wait = running.host.destroy_surface();
        assert_eq!(
            wait.wait_timeout(PATIENCE),
            Some(SurfaceRelease::Dropped),
            "a host blocked on a surface ack was never released"
        );
        thread::sleep(Duration::from_millis(20));
        stop.store(true, Ordering::Relaxed);
        for producer in producers {
            producer.join().unwrap();
        }
    }
}
