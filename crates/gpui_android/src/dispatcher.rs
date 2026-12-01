//! GPUI's task dispatcher.
//!
//! Main-thread tasks wake the `ALooper` on `gpui-main`. Background tasks run on a worker pool that
//! shares its time between priorities the way GPUI's Linux dispatcher does. Every thread here
//! sleeps without a timeout when it has nothing to do, so an idle app uses no CPU.

use std::{
    cmp::Ordering,
    collections::{BinaryHeap, VecDeque},
    ffi::c_int,
    mem,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

#[cfg(test)]
use std::sync::atomic::{self, AtomicU64};

use gpui::{PlatformDispatcher, Priority, RunnableVariant, profiler};

use crate::looper::Looper;

/// The fewest background workers, for devices that report one core.
const MIN_WORKERS: usize = 2;

/// Pop weights for high, medium and low priority work, indexed like [`PriorityTasks::tasks`].
const WEIGHTS: [u32; 3] = [
    Priority::High.weight(),
    Priority::Medium.weight(),
    Priority::Low.weight(),
];

/// Seeds the generator that picks a priority. The pick needs no unpredictability.
const PICK_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The longest delay honored, so an absurd duration cannot overflow `Instant`.
const MAX_DELAY: Duration = Duration::from_secs(60 * 60 * 24 * 365 * 100);

/// The `SCHED_FIFO` priority GPUI's Linux dispatcher gives audio threads.
const REALTIME_PRIORITY: c_int = 65;

/// Android's `THREAD_PRIORITY_URGENT_AUDIO`, for apps that may not use `SCHED_FIFO`.
const URGENT_AUDIO_NICE: c_int = -19;

/// Sends tasks to `gpui-main`, a background pool and a timer thread.
pub(crate) struct AndroidDispatcher {
    main_thread: thread::ThreadId,
    queues: Arc<Queues>,
    looper: Arc<Looper>,
}

/// The tasks waiting for `gpui-main`.
///
/// Dropping this ends the worker and timer threads, because a pending timer holds a reference to
/// the dispatcher and would otherwise keep them alive until it fires. Tasks still queued for
/// `gpui-main` are leaked: dropping one makes whatever awaits it panic.
pub(crate) struct MainTasks(Arc<Queues>);

/// Everything the dispatcher's threads share.
#[derive(Default)]
struct Queues {
    main: TaskQueue,
    background: TaskQueue,
    timers: Timers,
}

/// A blocking queue that shares pops between priorities by GPUI's weights, so low priority work
/// cannot starve. GPUI does not export its own queue on Android.
#[derive(Default)]
struct TaskQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
    /// How many times a blocked worker has woken.
    #[cfg(test)]
    wakeups: AtomicU64,
}

/// The queued tasks and whether the queue still accepts more.
#[derive(Default)]
struct QueueState {
    tasks: PriorityTasks<RunnableVariant>,
    closed: bool,
}

/// Items by priority. A pop picks among the non-empty priorities at random, in proportion to
/// their weights, and items of one priority stay in order.
struct PriorityTasks<T> {
    tasks: [VecDeque<T>; 3],
    random: u64,
}

/// Delayed tasks, soonest first.
#[derive(Default)]
struct Timers {
    state: Mutex<TimerState>,
    changed: Condvar,
    /// How many times the blocked timer thread has woken.
    #[cfg(test)]
    wakeups: AtomicU64,
}

/// The pending timers and whether the dispatcher is gone.
#[derive(Default)]
struct TimerState {
    queue: BinaryHeap<Timer>,
    next_sequence: u64,
    closed: bool,
}

/// One delayed task. The sequence keeps equal deadlines in the order they were scheduled.
struct Timer {
    deadline: Instant,
    sequence: u64,
    runnable: RunnableVariant,
}

impl AndroidDispatcher {
    /// Creates the dispatcher on `gpui-main`, returning the tasks its loop drains.
    pub(crate) fn new(looper: Arc<Looper>) -> (Self, MainTasks) {
        let queues = Arc::new(Queues::default());

        let workers = thread::available_parallelism()
            .map_or(MIN_WORKERS, |count| count.get().max(MIN_WORKERS));
        for index in 0..workers {
            let queues = queues.clone();
            thread::Builder::new()
                .name(format!("gpui-worker-{index}"))
                .spawn(move || {
                    while let Some(runnable) = queues.background.pop() {
                        run_task(runnable);
                    }
                })
                .expect("cannot start a gpui worker thread");
        }

        let timer_queues = queues.clone();
        thread::Builder::new()
            .name("gpui-timer".to_owned())
            .spawn(move || run_timers(&timer_queues.timers))
            .expect("cannot start the gpui timer thread");

        let tasks = MainTasks(queues.clone());
        let dispatcher = Self {
            main_thread: thread::current().id(),
            queues,
            looper,
        };
        (dispatcher, tasks)
    }

    /// How many times the worker and timer threads have woken from a sleep.
    #[cfg(all(test, feature = "fake-host"))]
    pub(crate) fn thread_wakeups(&self) -> u64 {
        self.queues
            .background
            .wakeups
            .load(atomic::Ordering::SeqCst)
            + self.queues.timers.wakeups.load(atomic::Ordering::SeqCst)
    }
}

impl MainTasks {
    /// The next task for `gpui-main`, if one is waiting.
    pub(crate) fn try_pop(&self) -> Option<RunnableVariant> {
        self.0.main.state().tasks.pop()
    }
}

impl Drop for MainTasks {
    fn drop(&mut self) {
        self.0.main.close();
        while let Some(runnable) = self.try_pop() {
            mem::forget(runnable);
        }
        self.0.stop_threads();
    }
}

impl Queues {
    /// Ends the workers once they finish what is queued, and ends the timer thread.
    fn stop_threads(&self) {
        self.background.close();
        self.timers.close();
    }
}

impl TaskQueue {
    /// Queues a task, handing it back if the queue is closed.
    fn push(&self, priority: Priority, runnable: RunnableVariant) -> Result<(), RunnableVariant> {
        let mut state = self.state();
        if state.closed {
            return Err(runnable);
        }
        state.tasks.push(priority, runnable);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    /// Blocks for the next task. Returns `None` once the queue is closed and empty.
    fn pop(&self) -> Option<RunnableVariant> {
        let mut state = self.state();
        loop {
            if let Some(runnable) = state.tasks.pop() {
                return Some(runnable);
            }
            if state.closed {
                return None;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            #[cfg(test)]
            self.wakeups.fetch_add(1, atomic::Ordering::SeqCst);
        }
    }

    /// Refuses new tasks and wakes every blocked worker.
    fn close(&self) {
        self.state().closed = true;
        self.ready.notify_all();
    }

    fn state(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T> Default for PriorityTasks<T> {
    fn default() -> Self {
        Self {
            tasks: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            random: PICK_SEED,
        }
    }
}

impl<T> PriorityTasks<T> {
    /// Queues an item. Realtime work never reaches a queue through GPUI, so it counts as high.
    fn push(&mut self, priority: Priority, item: T) {
        let index = match priority {
            Priority::RealtimeAudio | Priority::High => 0,
            Priority::Medium => 1,
            Priority::Low => 2,
        };
        self.tasks[index].push_back(item);
    }

    /// Pops from a non-empty priority chosen in proportion to its weight.
    fn pop(&mut self) -> Option<T> {
        let mass: u32 = self
            .tasks
            .iter()
            .zip(WEIGHTS)
            .filter(|(tasks, _)| !tasks.is_empty())
            .map(|(_, weight)| weight)
            .sum();
        if mass == 0 {
            return None;
        }
        let mut roll = (self.next_random() % u64::from(mass)) as u32;
        for (tasks, weight) in self.tasks.iter_mut().zip(WEIGHTS) {
            if tasks.is_empty() {
                continue;
            }
            if roll < weight {
                return tasks.pop_front();
            }
            roll -= weight;
        }
        None
    }

    /// Advances a small xorshift generator. GPUI's `rand` is not a dependency of this crate.
    fn next_random(&mut self) -> u64 {
        let mut value = self.random;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.random = value;
        value
    }
}

impl Drop for AndroidDispatcher {
    fn drop(&mut self) {
        self.queues.stop_threads();
    }
}

impl PlatformDispatcher for AndroidDispatcher {
    fn is_main_thread(&self) -> bool {
        thread::current().id() == self.main_thread
    }

    fn dispatch(&self, runnable: RunnableVariant, priority: Priority) {
        if let Err(runnable) = self.queues.background.push(priority, runnable) {
            // The pool is gone. Dropping a scheduled runnable makes its awaiter panic.
            mem::forget(runnable);
        }
    }

    fn dispatch_on_main_thread(&self, runnable: RunnableVariant, priority: Priority) {
        match self.queues.main.push(priority, runnable) {
            Ok(()) => self.looper.wake(),
            // The loop has ended. The runnable may hold a !Send future, so it cannot be
            // dropped here.
            Err(runnable) => mem::forget(runnable),
        }
    }

    fn dispatch_after(&self, duration: Duration, runnable: RunnableVariant) {
        let timers = &self.queues.timers;
        let mut state = timers.state();
        if state.closed {
            mem::forget(runnable);
            return;
        }
        let deadline = Instant::now() + duration.min(MAX_DELAY);
        let soonest = state
            .queue
            .peek()
            .is_none_or(|timer| deadline < timer.deadline);
        let sequence = state.next_sequence;
        state.next_sequence += 1;
        state.queue.push(Timer {
            deadline,
            sequence,
            runnable,
        });
        drop(state);
        // A later timer cannot shorten the current sleep, so leave the thread asleep.
        if soonest {
            timers.changed.notify_one();
        }
    }

    fn spawn_realtime(&self, f: Box<dyn FnOnce() + Send>) {
        thread::Builder::new()
            .name("gpui-realtime".to_owned())
            .spawn(move || {
                raise_thread_priority();
                f();
            })
            .expect("cannot start a realtime thread");
    }
}

impl Timers {
    /// Ends the timer thread.
    fn close(&self) {
        self.state().closed = true;
        self.changed.notify_one();
    }

    fn state(&self) -> MutexGuard<'_, TimerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl PartialEq for Timer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Timer {}

impl PartialOrd for Timer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Timer {
    /// Reversed, because `BinaryHeap` pops the greatest item and the soonest must come first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .deadline
            .cmp(&self.deadline)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

/// Runs timers as they fall due, until the dispatcher is dropped.
fn run_timers(timers: &Timers) {
    let mut state = timers.state();
    loop {
        if state.closed {
            // Dropping a scheduled runnable makes its awaiter panic, so leave them pending.
            for timer in mem::take(&mut state.queue) {
                mem::forget(timer.runnable);
            }
            return;
        }
        let now = Instant::now();
        match state.queue.peek().map(|timer| timer.deadline) {
            Some(deadline) if deadline <= now => {
                let Some(timer) = state.queue.pop() else {
                    continue;
                };
                drop(state);
                run_task(timer.runnable);
                state = timers.state();
            }
            Some(deadline) => {
                state = timers
                    .changed
                    .wait_timeout(state, deadline - now)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
                #[cfg(test)]
                timers.wakeups.fetch_add(1, atomic::Ordering::SeqCst);
            }
            None => {
                state = timers
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                #[cfg(test)]
                timers.wakeups.fetch_add(1, atomic::Ordering::SeqCst);
            }
        }
    }
}

/// Runs one task with the profiler told about it.
fn run_task(runnable: RunnableVariant) {
    let metadata = runnable.metadata();
    profiler::update_running_task(metadata.spawned, metadata.location);
    runnable.run();
    profiler::save_task_timing();
}

/// Gives the calling thread `SCHED_FIFO` as on Linux, or Android's urgent audio priority when the
/// app is not allowed `SCHED_FIFO`. The thread still runs if both are refused.
fn raise_thread_priority() {
    // SAFETY: all-zero is a valid `sched_param`.
    let mut param: libc::sched_param = unsafe { mem::zeroed() };
    param.sched_priority = REALTIME_PRIORITY;
    // SAFETY: `pthread_self` is always valid and `param` is initialized.
    let fifo =
        unsafe { libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param) };
    if fifo == 0 {
        return;
    }
    // SAFETY: takes no pointers. On Linux, `who = 0` with PRIO_PROCESS means the calling thread.
    let nice = unsafe { libc::setpriority(libc::PRIO_PROCESS as _, 0, URGENT_AUDIO_NICE) };
    if nice != 0 {
        log::warn!("android: cannot raise a realtime thread's priority");
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::{
        Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering},
        mpsc,
    };

    use gpui::BackgroundExecutor;

    use super::*;

    /// Long enough for a loaded VM, and only reached when a test is failing.
    const PATIENCE: Duration = Duration::from_secs(20);

    /// Collects the runnable an executor schedules, so tests can hand it to the real dispatcher.
    #[derive(Default)]
    struct Capture(Mutex<Vec<RunnableVariant>>);

    impl PlatformDispatcher for Capture {
        fn is_main_thread(&self) -> bool {
            false
        }

        fn dispatch(&self, runnable: RunnableVariant, _priority: Priority) {
            self.0.lock().unwrap().push(runnable);
        }

        fn dispatch_on_main_thread(&self, runnable: RunnableVariant, _priority: Priority) {
            self.0.lock().unwrap().push(runnable);
        }

        fn dispatch_after(&self, _duration: Duration, runnable: RunnableVariant) {
            self.0.lock().unwrap().push(runnable);
        }

        fn spawn_realtime(&self, _f: Box<dyn FnOnce() + Send>) {
            unreachable!("tests only capture queued tasks");
        }
    }

    /// Sets a flag when dropped.
    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, AtomicOrdering::SeqCst);
        }
    }

    /// Wraps `f` in a real GPUI runnable.
    pub(crate) fn task(f: impl FnOnce() + Send + 'static) -> RunnableVariant {
        let capture = Arc::new(Capture::default());
        BackgroundExecutor::new(capture.clone())
            .spawn(async move { f() })
            .detach();
        let runnable = capture.0.lock().unwrap().pop();
        runnable.expect("spawning schedules the task")
    }

    fn dispatcher() -> (AndroidDispatcher, MainTasks) {
        AndroidDispatcher::new(Arc::new(Looper::default()))
    }

    /// Waits for every thread sharing `queues` to end.
    fn assert_threads_end(queues: &Weak<Queues>) {
        let deadline = Instant::now() + PATIENCE;
        while queues.strong_count() > 0 {
            assert!(Instant::now() < deadline, "dispatcher threads did not exit");
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// The share of pops each priority wins while `present` priorities all stay non-empty.
    fn shares(present: &[Priority]) -> [f64; 3] {
        const POPS: usize = 200_000;
        let mut tasks = PriorityTasks::default();
        for priority in present {
            tasks.push(*priority, *priority);
        }
        let mut counts = [0usize; 3];
        for _ in 0..POPS {
            let priority = tasks.pop().unwrap();
            let index = match priority {
                Priority::High => 0,
                Priority::Medium => 1,
                _ => 2,
            };
            counts[index] += 1;
            tasks.push(priority, priority);
        }
        counts.map(|count| count as f64 / POPS as f64)
    }

    fn assert_shares(actual: [f64; 3], expected: [f64; 3]) {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 0.01,
                "share {actual} is not near {expected}"
            );
        }
    }

    #[test]
    fn priorities_share_pops_by_gpui_weight() {
        use Priority::{High, Low, Medium};
        assert_shares(shares(&[High, Medium, Low]), [0.6, 0.3, 0.1]);
        assert_shares(shares(&[High, Low]), [6.0 / 7.0, 0.0, 1.0 / 7.0]);
        assert_shares(shares(&[Medium, Low]), [0.0, 0.75, 0.25]);
        assert_shares(shares(&[Low]), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn one_priority_stays_in_order() {
        let mut tasks = PriorityTasks::default();
        for value in 0..100 {
            tasks.push(Priority::Medium, value);
        }
        let popped = std::iter::from_fn(|| tasks.pop()).collect::<Vec<_>>();
        assert_eq!(popped, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn every_queued_item_comes_out_once() {
        let mut tasks = PriorityTasks::default();
        for value in 0..300 {
            let priority = match value % 3 {
                0 => Priority::High,
                1 => Priority::Medium,
                _ => Priority::Low,
            };
            tasks.push(priority, value);
        }
        let mut popped = std::iter::from_fn(|| tasks.pop()).collect::<Vec<_>>();
        popped.sort_unstable();
        assert_eq!(popped, (0..300).collect::<Vec<_>>());
    }

    #[test]
    fn realtime_priority_queued_by_mistake_does_not_panic() {
        let mut tasks = PriorityTasks::default();
        tasks.push(Priority::RealtimeAudio, 1);
        assert_eq!(tasks.pop(), Some(1));
    }

    #[test]
    fn background_tasks_run_on_workers_under_load() {
        const PRODUCERS: usize = 4;
        const TASKS: usize = 500;

        let (dispatcher, _main) = dispatcher();
        let dispatcher = Arc::new(dispatcher);
        let (done, finished) = mpsc::channel();
        let producers = (0..PRODUCERS)
            .map(|_| {
                let dispatcher = dispatcher.clone();
                let done = done.clone();
                thread::spawn(move || {
                    for index in 0..TASKS {
                        let done = done.clone();
                        let priority = match index % 3 {
                            0 => Priority::High,
                            1 => Priority::Medium,
                            _ => Priority::Low,
                        };
                        dispatcher.dispatch(
                            task(move || {
                                let name = thread::current().name().map(str::to_owned);
                                done.send(name).unwrap();
                            }),
                            priority,
                        );
                    }
                })
            })
            .collect::<Vec<_>>();
        for producer in producers {
            producer.join().unwrap();
        }
        for _ in 0..PRODUCERS * TASKS {
            let name = finished.recv_timeout(PATIENCE).unwrap().unwrap();
            assert!(name.starts_with("gpui-worker-"), "ran on {name}");
        }
    }

    #[test]
    fn delayed_tasks_run_in_deadline_order_and_not_early() {
        let (dispatcher, _main) = dispatcher();
        let (done, fired) = mpsc::channel();
        let start = Instant::now();
        for millis in [900u64, 300, 600] {
            let done = done.clone();
            dispatcher.dispatch_after(
                Duration::from_millis(millis),
                task(move || done.send((millis, start.elapsed())).unwrap()),
            );
        }
        let mut order = Vec::new();
        for _ in 0..3 {
            let (millis, elapsed) = fired.recv_timeout(PATIENCE).unwrap();
            assert!(
                elapsed >= Duration::from_millis(millis),
                "{millis}ms ran early"
            );
            order.push(millis);
        }
        assert_eq!(order, [300, 600, 900]);
    }

    #[test]
    fn a_sooner_timer_interrupts_a_long_sleep() {
        let (dispatcher, _main) = dispatcher();
        dispatcher.dispatch_after(Duration::from_secs(3600), task(|| {}));
        thread::sleep(Duration::from_millis(30));
        let (done, fired) = mpsc::channel();
        dispatcher.dispatch_after(
            Duration::from_millis(10),
            task(move || done.send(()).unwrap()),
        );
        fired.recv_timeout(PATIENCE).unwrap();
    }

    #[test]
    fn equal_deadlines_keep_their_scheduling_order() {
        let deadline = Instant::now();
        let mut heap = BinaryHeap::new();
        for sequence in [2, 0, 1] {
            heap.push(Timer {
                deadline,
                sequence,
                runnable: task(|| {}),
            });
        }
        let order = std::iter::from_fn(|| heap.pop().map(|timer| timer.sequence));
        assert_eq!(order.collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn an_absurd_delay_does_not_panic() {
        let (dispatcher, _main) = dispatcher();
        dispatcher.dispatch_after(Duration::MAX, task(|| {}));
        let (done, fired) = mpsc::channel();
        dispatcher.dispatch_after(
            Duration::from_millis(1),
            task(move || done.send(()).unwrap()),
        );
        fired.recv_timeout(PATIENCE).unwrap();
    }

    #[test]
    fn realtime_work_runs_even_without_scheduling_rights() {
        let (dispatcher, _main) = dispatcher();
        let (done, ran) = mpsc::channel();
        dispatcher.spawn_realtime(Box::new(move || {
            done.send(thread::current().name().map(str::to_owned))
                .unwrap();
        }));
        let name = ran.recv_timeout(PATIENCE).unwrap();
        assert_eq!(name.as_deref(), Some("gpui-realtime"));
    }

    #[test]
    fn workers_finish_accepted_tasks_on_shutdown() {
        const TASKS: usize = 2_000;

        let (dispatcher, main) = dispatcher();
        let queues = Arc::downgrade(&dispatcher.queues);
        let ran = Arc::new(AtomicUsize::new(0));
        for _ in 0..TASKS {
            let ran = ran.clone();
            dispatcher.dispatch(
                task(move || {
                    ran.fetch_add(1, AtomicOrdering::SeqCst);
                }),
                Priority::Low,
            );
        }
        drop(main);
        drop(dispatcher);
        assert_threads_end(&queues);
        assert_eq!(ran.load(AtomicOrdering::SeqCst), TASKS);
    }

    #[test]
    fn shutdown_under_load_ends_every_thread() {
        let (dispatcher, main) = dispatcher();
        let queues = Arc::downgrade(&dispatcher.queues);
        let dispatcher = Arc::new(dispatcher);
        let stop = Arc::new(AtomicBool::new(false));
        let producers = (0..4)
            .map(|_| {
                let dispatcher = dispatcher.clone();
                let stop = stop.clone();
                thread::spawn(move || {
                    while !stop.load(AtomicOrdering::Relaxed) {
                        dispatcher.dispatch(task(|| {}), Priority::Medium);
                        dispatcher.dispatch_on_main_thread(task(|| {}), Priority::High);
                        dispatcher.dispatch_after(Duration::from_millis(1), task(|| {}));
                    }
                })
            })
            .collect::<Vec<_>>();
        thread::sleep(Duration::from_millis(100));

        drop(main);
        // Producers keep sending into closed queues, which must not panic.
        thread::sleep(Duration::from_millis(50));
        stop.store(true, AtomicOrdering::Relaxed);
        for producer in producers {
            producer.join().unwrap();
        }
        drop(dispatcher);
        assert_threads_end(&queues);
    }

    #[test]
    fn a_pending_timer_does_not_outlive_the_loop() {
        let (dispatcher, main) = dispatcher();
        let queues = Arc::downgrade(&dispatcher.queues);
        dispatcher.dispatch_after(Duration::from_secs(3600), task(|| {}));
        drop(main);
        drop(dispatcher);
        assert_threads_end(&queues);
    }

    #[test]
    fn shutdown_leaks_queued_main_tasks_instead_of_cancelling_them() {
        let (dispatcher, main) = dispatcher();
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = DropFlag(dropped.clone());
        dispatcher.dispatch_on_main_thread(
            task(move || {
                let _flag = flag;
            }),
            Priority::Medium,
        );
        drop(main);
        assert!(!dropped.load(AtomicOrdering::SeqCst));
    }
}
