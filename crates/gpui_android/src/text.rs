//! Fonts and text. Lane a7-text owns this module.

use std::{rc::Rc, sync::Arc};

use gpui::PlatformTextSystem;
use gpui_wgpu::CosmicTextSystem;

use crate::{Backend, HostConfiguration};

/// The family used when a requested font is missing.
const FALLBACK_FAMILY: &str = "Roboto";

/// Font scale and fallback state, once a7-text keeps them.
#[derive(Default)]
pub(crate) struct State {}

/// Builds the text system.
///
/// a7-text: add lazy system fallback for CJK, Arabic and emoji.
pub(crate) fn text_system() -> Arc<dyn PlatformTextSystem> {
    Arc::new(CosmicTextSystem::new(FALLBACK_FAMILY))
}

/// The configuration changed.
pub(crate) fn on_configuration(_backend: &Rc<Backend>, _configuration: &HostConfiguration) {
    // a7-text: apply the font scale.
}
