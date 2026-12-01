//! Touch, mouse and hardware keys. Lane a4-input owns this module.

use std::rc::Rc;

use gpui::PlatformKeyboardLayout;

use crate::{Backend, HostKey, MotionBatch};

/// The name reported for Android's key character map.
const LAYOUT: &str = "android";

/// Pointer tracking and modifiers, once a4-input keeps them.
#[derive(Default)]
pub(crate) struct State {}

/// The keyboard layout GPUI sees.
pub(crate) struct AndroidKeyboardLayout;

impl PlatformKeyboardLayout for AndroidKeyboardLayout {
    fn id(&self) -> &str {
        LAYOUT
    }

    fn name(&self) -> &str {
        LAYOUT
    }
}

/// Pointer input arrived.
pub(crate) fn on_motion(_backend: &Rc<Backend>, _batch: MotionBatch) {
    // a4-input: turn this into `TouchEvent`s and let GPUI's recognizer decide.
}

/// A hardware key arrived.
pub(crate) fn on_key(_backend: &Rc<Backend>, _key: HostKey) {
    // a4-input: turn this into key events.
}
