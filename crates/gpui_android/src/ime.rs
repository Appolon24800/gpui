//! Soft keyboard and text composition. Lane a5-ime owns this module.

use std::rc::Rc;

use crate::{Backend, ImeEdit};

/// The focused input and last snapshot, once a5-ime keeps them.
#[derive(Default)]
pub(crate) struct State {}

/// The keyboard edited the focused field.
pub(crate) fn on_edit(_backend: &Rc<Backend>, _edit: ImeEdit) {
    // a5-ime: apply this through GPUI's `InputHandler`, in UTF-16 offsets.
}
