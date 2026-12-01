//! Thermal, memory and URL events from the system. Lane a6-services owns this module.

use std::rc::Rc;

use crate::{Backend, HostThermal};

/// GPUI's service callbacks, once a6-services stores them.
#[derive(Default)]
pub(crate) struct State {}

/// Android asked the app to free memory.
pub(crate) fn on_trim_memory(_backend: &Rc<Backend>, _level: u32) {
    // a6-services: call `Platform::on_memory_warning`'s callback.
}

/// The thermal status changed.
pub(crate) fn on_thermal(_backend: &Rc<Backend>, _thermal: HostThermal) {
    // a6-services: store it and call `on_thermal_state_change`'s callback.
}

/// The app was asked to open URLs.
pub(crate) fn on_open_urls(_backend: &Rc<Backend>, _urls: Vec<String>) {
    // a6-services: call `Platform::on_open_urls`'s callback.
}
