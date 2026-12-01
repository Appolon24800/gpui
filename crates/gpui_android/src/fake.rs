//! An in-memory host, so backend lanes can test on x86 without a device.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use futures::channel::oneshot;

use crate::{
    A11yBridge, HostAnswer, HostCommand, HostEvent, HostEvents, HostPort, HostQuestion, HostSender,
    NativeSurface, SurfaceAck, SurfaceAckWait, channel,
};

/// Records commands, answers questions and injects events.
///
/// Questions get a working default: the clipboard and credentials live in memory, and a picker
/// returns what [`Self::set_picked`] set. [`Self::script_answer`] overrides the next answer, and
/// [`Self::hold_questions`] leaves questions pending until [`Self::answer_next`].
pub struct FakeHost {
    sender: HostSender,
    state: Mutex<FakeState>,
}

/// What [`FakeHost`] has seen and what it will answer.
#[derive(Default)]
struct FakeState {
    commands: Vec<HostCommand>,
    questions: Vec<HostQuestion>,
    clipboard: Option<String>,
    credentials: HashMap<String, (String, Vec<u8>)>,
    picked: Option<Vec<String>>,
    scripted: VecDeque<HostAnswer>,
    hold: bool,
    pending: VecDeque<oneshot::Sender<HostAnswer>>,
    a11y: Option<Arc<dyn A11yBridge>>,
}

/// Observes whether the backend has released a surface made by [`FakeHost::create_surface`].
#[derive(Clone, Debug)]
pub struct FakeSurface {
    released: Arc<AtomicBool>,
}

impl FakeSurface {
    /// True once the backend dropped its [`NativeSurface`].
    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }
}

impl FakeHost {
    /// Creates a host and the event stream to install beside it.
    pub fn new() -> (Arc<Self>, HostEvents) {
        let (sender, events) = channel();
        let host = Arc::new(Self {
            sender,
            state: Mutex::default(),
        });
        (host, events)
    }

    /// A sender for injecting events from another thread.
    pub fn sender(&self) -> HostSender {
        self.sender.clone()
    }

    /// Injects an event. Returns false when the backend is gone.
    pub fn inject(&self, event: HostEvent) -> bool {
        self.sender.send(event)
    }

    /// Injects `SurfaceCreated` with a fake surface and returns its observer.
    pub fn create_surface(&self) -> FakeSurface {
        let released = Arc::new(AtomicBool::new(false));
        let flag = released.clone();
        self.inject(HostEvent::SurfaceCreated(NativeSurface::fake(move || {
            flag.store(true, Ordering::SeqCst);
        })));
        FakeSurface { released }
    }

    /// Injects `SurfaceDestroyed` and returns the handle a real host would block on.
    pub fn destroy_surface(&self) -> SurfaceAckWait {
        let (ack, wait) = SurfaceAck::pair();
        self.inject(HostEvent::SurfaceDestroyed(ack));
        wait
    }

    /// Every command received so far, oldest first.
    pub fn commands(&self) -> Vec<HostCommand> {
        self.state().commands.clone()
    }

    /// Returns and clears the recorded commands.
    pub fn take_commands(&self) -> Vec<HostCommand> {
        std::mem::take(&mut self.state().commands)
    }

    /// Every question received so far, oldest first.
    pub fn questions(&self) -> Vec<HostQuestion> {
        self.state().questions.clone()
    }

    /// Returns and clears the recorded questions.
    pub fn take_questions(&self) -> Vec<HostQuestion> {
        std::mem::take(&mut self.state().questions)
    }

    /// Sets the fake clipboard's text.
    pub fn set_clipboard(&self, text: Option<String>) {
        self.state().clipboard = text;
    }

    /// The fake clipboard's text.
    pub fn clipboard(&self) -> Option<String> {
        self.state().clipboard.clone()
    }

    /// Sets what file and folder pickers return. `None` acts as a cancelled picker.
    pub fn set_picked(&self, uris: Option<Vec<String>>) {
        self.state().picked = uris;
    }

    /// Queues an answer that replaces the default for the next question.
    pub fn script_answer(&self, answer: HostAnswer) {
        self.state().scripted.push_back(answer);
    }

    /// While true, questions stay pending until [`Self::answer_next`] answers them.
    pub fn hold_questions(&self, hold: bool) {
        self.state().hold = hold;
    }

    /// Answers the oldest held question. Returns false if none is pending.
    pub fn answer_next(&self, answer: HostAnswer) -> bool {
        let Some(reply) = self.state().pending.pop_front() else {
            return false;
        };
        reply.send(answer).ok();
        true
    }

    /// Sets the bridge returned by [`HostPort::a11y`].
    pub fn set_a11y(&self, bridge: Option<Arc<dyn A11yBridge>>) {
        self.state().a11y = bridge;
    }

    fn state(&self) -> MutexGuard<'_, FakeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl HostPort for FakeHost {
    fn send(&self, command: HostCommand) {
        let mut state = self.state();
        if let HostCommand::WriteClipboard(text) = &command {
            state.clipboard = Some(text.clone());
        }
        state.commands.push(command);
    }

    fn ask(&self, question: HostQuestion) -> oneshot::Receiver<HostAnswer> {
        let (reply, receiver) = oneshot::channel();
        let mut state = self.state();
        state.questions.push(question.clone());
        if state.hold {
            state.pending.push_back(reply);
            return receiver;
        }
        let answer = match state.scripted.pop_front() {
            Some(answer) => answer,
            None => state.default_answer(question),
        };
        reply.send(answer).ok();
        receiver
    }

    fn a11y(&self) -> Option<Arc<dyn A11yBridge>> {
        self.state().a11y.clone()
    }
}

impl FakeState {
    /// Answers from the in-memory clipboard, credentials and picker result.
    fn default_answer(&mut self, question: HostQuestion) -> HostAnswer {
        match question {
            HostQuestion::ReadClipboard => HostAnswer::Clipboard(self.clipboard.clone()),
            HostQuestion::PickFiles(_) | HostQuestion::PickFolder(_) => {
                HostAnswer::Picked(self.picked.clone())
            }
            HostQuestion::ReadCredential { url } => {
                HostAnswer::Credential(self.credentials.get(&url).cloned())
            }
            HostQuestion::WriteCredential { url, user, secret } => {
                self.credentials.insert(url, (user, secret));
                HostAnswer::Done
            }
            HostQuestion::DeleteCredential { url } => {
                self.credentials.remove(&url);
                HostAnswer::Done
            }
        }
    }
}
