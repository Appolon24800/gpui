//! The device display. Lane a6-services owns this module.

use std::{cell::RefCell, fmt, rc::Rc, time::Duration};

use anyhow::Result;
use gpui::{
    Bounds, DisplayId, Pixels, PlatformDisplay, WindowAppearance, point, px,
    refresh_interval_from_hz, size,
};
use uuid::Uuid;

use crate::{Backend, HostConfiguration};

/// The latest configuration. There is no display to report until the host sends one.
#[derive(Default)]
pub(crate) struct State {
    configuration: RefCell<Option<HostConfiguration>>,
}

/// A snapshot of the display from the host's configuration.
pub(crate) struct AndroidDisplay {
    id: u64,
    bounds: Bounds<Pixels>,
    refresh_interval: Option<Duration>,
}

impl State {
    /// The display as last configured.
    pub(crate) fn current(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let configuration = self.configuration.borrow();
        let configuration = configuration.as_ref()?;
        let density = configuration.density.max(f32::EPSILON);
        Some(Rc::new(AndroidDisplay {
            id: configuration.display_id,
            bounds: Bounds::new(
                point(px(0.), px(0.)),
                size(
                    px(configuration.display_width as f32 / density),
                    px(configuration.display_height as f32 / density),
                ),
            ),
            refresh_interval: refresh_interval_from_hz(f64::from(configuration.refresh_rate)),
        }))
    }

    /// The system appearance, light until the host says otherwise.
    pub(crate) fn appearance(&self) -> WindowAppearance {
        match self
            .configuration
            .borrow()
            .as_ref()
            .is_some_and(|configuration| configuration.dark)
        {
            true => WindowAppearance::Dark,
            false => WindowAppearance::Light,
        }
    }
}

impl PlatformDisplay for AndroidDisplay {
    fn id(&self) -> DisplayId {
        DisplayId::new(self.id)
    }

    fn uuid(&self) -> Result<Uuid> {
        Ok(Uuid::from_u64_pair(0, self.id))
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.bounds
    }

    fn refresh_interval(&self) -> Option<Duration> {
        self.refresh_interval
    }
}

impl fmt::Debug for AndroidDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AndroidDisplay")
            .field("id", &self.id)
            .field("bounds", &self.bounds)
            .finish()
    }
}

/// Stores the new configuration.
///
/// a6-services: report display and appearance changes to GPUI's callbacks.
pub(crate) fn on_configuration(backend: &Rc<Backend>, configuration: &HostConfiguration) {
    *backend.display.configuration.borrow_mut() = Some(configuration.clone());
}
