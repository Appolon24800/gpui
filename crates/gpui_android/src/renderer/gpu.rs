//! The real GPU driver, over `gpui_wgpu`.

use std::{ffi::c_void, ptr::NonNull, sync::Arc};

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, GpuSpecs, PlatformAtlas, Scene, Size};
use gpui_wgpu::{GpuContext, WgpuRenderer, WgpuSurfaceConfig, wgpu};
use raw_window_handle::{
    AndroidNdkWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle,
    RawWindowHandle, WindowHandle,
};

use super::Driver;
use crate::{NativeSurface, surface::SurfaceSize};

/// Draws through one `WgpuRenderer`, created on the first attach.
#[derive(Default)]
pub(super) struct WgpuDriver {
    context: GpuContext,
    renderer: Option<WgpuRenderer>,
    transparent: bool,
}

/// A window handle lent to wgpu for the length of one call.
///
/// `WgpuRenderer` keeps a clone inside the wgpu instance for the display handle, for as long as
/// the process runs. An owning clone would keep every `ANativeWindow` alive, so a clone here
/// carries no window at all and can only answer for the display.
#[derive(Debug)]
struct LentWindow {
    window: Option<NonNull<c_void>>,
}

// SAFETY: this is only a pointer to a reference-counted `ANativeWindow`, whose functions may be
// called from any thread, and only the value built in `LentWindow::new` carries it.
unsafe impl Send for LentWindow {}
// SAFETY: as above, and shared references only read the pointer.
unsafe impl Sync for LentWindow {}

impl LentWindow {
    /// Lends `surface`'s window. Drop this before `surface`.
    fn new(surface: &NativeSurface) -> Self {
        Self {
            window: NonNull::new(surface.as_ptr()),
        }
    }
}

impl Clone for LentWindow {
    fn clone(&self) -> Self {
        Self { window: None }
    }
}

impl HasWindowHandle for LentWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let window = self.window.ok_or(HandleError::Unavailable)?;
        let handle = AndroidNdkWindowHandle::new(window);
        // SAFETY: the surface this was lent from outlives this value.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::AndroidNdk(handle)) })
    }
}

impl HasDisplayHandle for LentWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::android())
    }
}

impl Driver for WgpuDriver {
    fn attach(&mut self, surface: &NativeSurface, size: SurfaceSize) -> Result<()> {
        let window = LentWindow::new(surface);
        let Some(renderer) = &mut self.renderer else {
            // Mailbox keeps a slow acquire from stalling `gpui-main` while Android waits on it
            // during `surfaceDestroyed`. The renderer falls back to Fifo if it is missing.
            let config = surface_config(size, self.transparent, Some(wgpu::PresentMode::Mailbox));
            let renderer = WgpuRenderer::new(self.context.clone(), &window, config, None)
                .context("cannot create the renderer")?;
            self.renderer = Some(renderer);
            return Ok(());
        };
        if renderer.device_lost() {
            renderer.update_drawable_size(device_size(size));
            return renderer
                .recover(&window)
                .context("cannot recover the gpu device");
        }
        let instance = self
            .context
            .borrow()
            .as_ref()
            .context("cannot replace a surface without a gpu context")?
            .instance
            .clone();
        // `replace_surface` does not check a requested mode, so keep the one already validated.
        renderer
            .replace_surface(
                &window,
                surface_config(size, self.transparent, None),
                &instance,
            )
            .context("cannot replace the surface")
    }

    fn detach(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.unconfigure_surface();
        }
    }

    fn resize(&mut self, size: SurfaceSize) {
        if let Some(renderer) = &mut self.renderer {
            renderer.update_drawable_size(device_size(size));
        }
    }

    fn device_lost(&self) -> bool {
        self.renderer
            .as_ref()
            .is_some_and(WgpuRenderer::device_lost)
    }

    fn recover(&mut self, surface: &NativeSurface) -> Result<()> {
        let renderer = self
            .renderer
            .as_mut()
            .context("cannot recover without a renderer")?;
        renderer
            .recover(&LentWindow::new(surface))
            .context("cannot recover the gpu device")
    }

    fn draw(&mut self, scene: &Scene) -> bool {
        self.renderer
            .as_mut()
            .is_some_and(|renderer| renderer.draw(scene))
    }

    fn take_needs_redraw(&mut self) -> bool {
        self.renderer
            .as_mut()
            .is_some_and(WgpuRenderer::needs_redraw)
    }

    fn sprite_atlas(&self) -> Option<Arc<dyn PlatformAtlas>> {
        let renderer = self.renderer.as_ref()?;
        Some(renderer.sprite_atlas().clone())
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.renderer.as_ref()?.gpu_specs()
    }

    fn set_transparent(&mut self, transparent: bool) {
        self.transparent = transparent;
        if let Some(renderer) = &mut self.renderer {
            renderer.update_transparency(transparent);
        }
    }

    fn release_idle(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.release_idle_targets();
        }
    }
}

/// Builds a surface configuration. A `None` mode keeps the renderer's current present mode.
fn surface_config(
    size: SurfaceSize,
    transparent: bool,
    preferred_present_mode: Option<wgpu::PresentMode>,
) -> WgpuSurfaceConfig {
    WgpuSurfaceConfig {
        size: device_size(size),
        transparent,
        preferred_present_mode,
    }
}

/// Converts a surface size to GPUI's signed device pixels.
fn device_size(size: SurfaceSize) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(i32::try_from(size.width).unwrap_or(i32::MAX)),
        height: DevicePixels(i32::try_from(size.height).unwrap_or(i32::MAX)),
    }
}
