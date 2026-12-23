//! Hands a decoded image to the renderer ahead of the frame that first paints it.
//!
//! The first frame to paint an image copies it into the atlas: once to give it a border, once
//! to put its channels in the order the atlas has, and once into memory the GPU reads. That is a
//! millisecond or more for each cover on a phone, on the thread that draws, and a page often
//! shows a dozen new ones at once. A thread that decodes images can call [`preload_image`]
//! before it hands one on, and a renderer that takes images from other threads says how with
//! [`set_image_preloader`].

use crate::RenderImage;
use std::sync::{Arc, Mutex};

type Preload = Arc<dyn Fn(&Arc<RenderImage>) + Send + Sync>;

static PRELOAD: Mutex<Option<Preload>> = Mutex::new(None);

/// Sets what [`preload_image`] does, replacing whatever was set before.
pub fn set_image_preloader(preload: Option<Preload>) {
    *PRELOAD.lock().unwrap_or_else(|error| error.into_inner()) = preload;
}

/// Asks the renderer to take in the first frame of `image`, when it said how. Call it before
/// anything can paint the image. Painting takes in an image that was not preloaded as before.
pub fn preload_image(image: &Arc<RenderImage>) {
    let preload = PRELOAD
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    if let Some(preload) = preload {
        preload(image);
    }
}
