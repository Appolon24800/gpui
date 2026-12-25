use anyhow::{Context as _, Result};
use etagere::{AtlasAllocator, size2};
use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureList, AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, RenderImage,
    RenderImageParams, Size,
};
use parking_lot::Mutex;
use std::{
    borrow::Cow,
    ops,
    sync::{Arc, Weak},
};
#[cfg(not(target_family = "wasm"))]
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use crate::WgpuContext;

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    size2(size.width.0, size.height.0)
}

fn etagere_point_to_device(point: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels(point.x),
        y: DevicePixels(point.y),
    }
}

#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct ReclaimPollState {
    running: bool,
    pending: Option<Arc<AtomicBool>>,
    stopped: bool,
}

/// How large the buffers of the belt images are staged in are, and how much one frame can put
/// into them before they are given back.
const BELT_CHUNK: u64 = 4 << 20;
const BELT_KEPT: u64 = 2 * BELT_CHUNK;

pub struct WgpuAtlas {
    state: Arc<Mutex<AtlasState<WgpuAtlasTextures>>>,
    glyphs_invalidated: AtlasInvalidationFlag,
    /// The images [`Self::preloader`] took in, so that one dropped before anything painted it does
    /// not keep its tile.
    preloaded: Arc<Mutex<Vec<(Weak<RenderImage>, AtlasKey)>>>,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for WgpuAtlas {
    fn drop(&mut self) {
        self.state.lock().backend.reclaim_poll.lock().stopped = true;
    }
}

struct WgpuAtlasTextures {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    max_texture_size: u32,
    color_texture_format: wgpu::TextureFormat,
    storage: WgpuAtlasStorage,
    /// Tiles whose pixels wait for the next frame's submission.
    uploads: Vec<Upload>,
    /// What a phone puts the images in that a frame takes in itself, see
    /// [`WgpuAtlasTextures::stage`], and how much it holds for the next one.
    belt: Option<(wgpu::util::StagingBelt, u64)>,
    next_texture_generation: u64,
    dropped_textures: bool,
    dropped_texture_count: u64,
    #[cfg(not(target_family = "wasm"))]
    reclaim_poll: Arc<Mutex<ReclaimPollState>>,
}

/// An image the next frame carries over: its pixels, in rows of `bytes_per_row` from `offset`,
/// and the tile of `texture` they are for.
struct Upload {
    tile: AtlasTile,
    texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    offset: u64,
    bytes_per_row: u32,
}

pub struct WgpuTextureInfo {
    pub view: wgpu::TextureView,
    /// Distinguishes new textures that reuse an [`AtlasTextureId`].
    pub generation: u64,
}

impl WgpuAtlas {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
    ) -> Self {
        let max_texture_size = device.limits().max_texture_dimension_2d;
        let state = AtlasState::new(WgpuAtlasTextures {
            device,
            queue,
            max_texture_size,
            color_texture_format,
            storage: WgpuAtlasStorage::default(),
            uploads: Vec::new(),
            belt: None,
            next_texture_generation: 0,
            dropped_textures: false,
            dropped_texture_count: 0,
            #[cfg(not(target_family = "wasm"))]
            reclaim_poll: Arc::new(Mutex::new(ReclaimPollState::default())),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        WgpuAtlas {
            state: Arc::new(Mutex::new(state)),
            glyphs_invalidated,
            preloaded: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn from_context(context: &WgpuContext) -> Self {
        Self::new(
            context.device.clone(),
            context.queue.clone(),
            context.color_texture_format(),
        )
    }

    /// What [`Self::preload`]s images into this atlas from any thread, for as long as it lives.
    pub(crate) fn preloader(&self) -> impl Fn(&Arc<RenderImage>) + Send + Sync + 'static {
        let (state, preloaded) = (Arc::downgrade(&self.state), Arc::downgrade(&self.preloaded));
        move |image| {
            if let (Some(state), Some(preloaded)) = (state.upgrade(), preloaded.upgrade()) {
                Self::preload(&state, &preloaded, image);
            }
        }
    }

    /// Takes in the first frame of `image` before anything paints it, from any thread. The next
    /// frame carries its pixels over, see [`Self::uploads`].
    ///
    /// The thread that draws looks tiles up all the time and writes to the queue in every frame,
    /// and wgpu holds a lock of the queue for as long as `Queue::write_texture` copies. So the
    /// pixels go into a buffer of their own, and the atlas is locked only to find them a place.
    fn preload(
        atlas: &Mutex<AtlasState<WgpuAtlasTextures>>,
        preloaded: &Mutex<Vec<(Weak<RenderImage>, AtlasKey)>>,
        image: &Arc<RenderImage>,
    ) {
        let key = AtlasKey::Image(RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        });
        let Some(bytes) = image.as_bytes(0) else {
            return;
        };
        let (device, format) = {
            let state = atlas.lock();
            if state.contains(&key) {
                return;
            }
            let textures = &state.backend;
            (Arc::clone(&textures.device), textures.color_texture_format)
        };
        let size = image.size(0);
        let Some((buffer, bytes_per_row)) =
            staged(&device, size, &swizzle_upload_data(bytes, format))
        else {
            return;
        };

        let mut state = atlas.lock();
        // The device can have been replaced meanwhile.
        if state.contains(&key) || !Arc::ptr_eq(&state.backend.device, &device) {
            return;
        }
        let Some(tile) = state.backend.allocate(size, key.texture_kind(), true) else {
            return;
        };
        let Some(texture) = state.backend.storage.get(tile.texture_id) else {
            return;
        };
        let texture = texture.texture.clone();
        state.backend.uploads.push(Upload {
            tile,
            texture,
            buffer,
            offset: 0,
            bytes_per_row,
        });
        state.adopt(key.clone(), tile);
        drop(state);

        let mut dropped = Vec::new();
        let mut preloaded = preloaded.lock();
        preloaded.retain(|(image, key)| {
            let alive = image.strong_count() > 0;
            if !alive {
                dropped.push(key.clone());
            }
            alive
        });
        preloaded.push((Arc::downgrade(image), key));
        drop(preloaded);
        for key in &dropped {
            Self::remove_from(atlas, key);
        }
    }

    fn remove_from(atlas: &Mutex<AtlasState<WgpuAtlasTextures>>, key: &AtlasKey) {
        #[cfg(not(target_family = "wasm"))]
        let reclaim_targets = {
            let mut state = atlas.lock();
            let dropped_before = state.backend.dropped_texture_count;
            state.remove(key);
            (state.backend.dropped_texture_count != dropped_before).then(|| {
                (
                    Arc::clone(&state.backend.device),
                    Arc::clone(&state.backend.queue),
                    Arc::clone(&state.backend.reclaim_poll),
                )
            })
        };
        #[cfg(target_family = "wasm")]
        atlas.lock().remove(key);
        #[cfg(not(target_family = "wasm"))]
        if let Some((device, queue, reclaim_poll)) = reclaim_targets {
            match device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => {}
                Ok(_) => Self::schedule_reclaim_poll_with(device, queue, reclaim_poll),
                Err(error) => log::debug!("wgpu atlas remove poll skipped: {error}"),
            }
        }
    }

    /// The commands that carry over the images taken in since the last call. Submit them ahead
    /// of a frame that may sample one.
    pub(crate) fn uploads(&self) -> Option<wgpu::CommandBuffer> {
        let mut state = self.state.lock();
        let textures = &mut state.backend;
        if textures.uploads.is_empty() {
            return None;
        }
        let mut encoder = textures
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atlas_uploads"),
            });
        for upload in textures.uploads.drain(..) {
            let Bounds { origin, size } = upload.tile.bounds;
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &upload.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: upload.offset,
                        bytes_per_row: Some(upload.bytes_per_row),
                        rows_per_image: None,
                    },
                },
                texel_origin(&upload.texture, origin),
                texel_extent(size),
            );
        }
        if let Some((belt, held)) = &mut textures.belt {
            belt.finish_and_recall_on_submit(&encoder);
            // It keeps every buffer it ever needed, so a rare large one starts it over.
            if std::mem::take(held) > BELT_KEPT {
                textures.belt = None;
            }
        }
        Some(encoder.finish())
    }

    pub fn take_dropped_textures(&self) -> bool {
        std::mem::take(&mut self.state.lock().backend.dropped_textures)
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn schedule_reclaim_poll(&self) {
        let (device, queue, reclaim_poll) = {
            let state = self.state.lock();
            (
                Arc::clone(&state.backend.device),
                Arc::clone(&state.backend.queue),
                Arc::clone(&state.backend.reclaim_poll),
            )
        };
        Self::schedule_reclaim_poll_with(device, queue, reclaim_poll);
    }

    #[cfg(not(target_family = "wasm"))]
    fn schedule_reclaim_poll_with(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        reclaim_poll: Arc<Mutex<ReclaimPollState>>,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        queue.on_submitted_work_done({
            let done = Arc::clone(&done);
            move || {
                done.store(true, Ordering::Release);
            }
        });

        let mut state = reclaim_poll.lock();
        if state.stopped {
            return;
        }
        state.pending = Some(done);
        if state.running {
            return;
        }
        state.running = true;
        drop(state);

        if let Err(error) = std::thread::Builder::new()
            .name("wgpu-atlas-reclaim".to_owned())
            .spawn({
                let reclaim_poll = Arc::clone(&reclaim_poll);
                move || {
                    loop {
                        let mut target_done = {
                            let mut state = reclaim_poll.lock();
                            if state.stopped {
                                state.running = false;
                                break;
                            }
                            let Some(done) = state.pending.take() else {
                                state.running = false;
                                break;
                            };
                            done
                        };
                        let mut delay_ms = 16u64;
                        loop {
                            if target_done.load(Ordering::Acquire) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(delay_ms));
                            {
                                let mut state = reclaim_poll.lock();
                                if state.stopped {
                                    state.running = false;
                                    return;
                                }
                            }
                            match device.poll(wgpu::PollType::Poll) {
                                Ok(wgpu::PollStatus::QueueEmpty) => break,
                                Ok(_) => {
                                    if target_done.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let mut state = reclaim_poll.lock();
                                    if state.stopped {
                                        state.running = false;
                                        return;
                                    }
                                    if let Some(newer_done) = state.pending.take() {
                                        target_done = newer_done;
                                        delay_ms = 16;
                                    } else {
                                        delay_ms = (delay_ms * 2).min(250);
                                    }
                                }
                                Err(error) => {
                                    log::debug!("wgpu atlas reclaim poll stopped: {error}");
                                    reclaim_poll.lock().running = false;
                                    return;
                                }
                            }
                        }
                    }
                }
            })
        {
            log::warn!("failed to spawn wgpu atlas reclaim thread: {error}");
            reclaim_poll.lock().running = false;
        }
    }

    /// Writes every glyph tile staged since the last call with one upload per mask texture.
    /// Call it before submitting a frame that may sample new glyphs.
    pub(crate) fn flush_masks(&self) {
        if !cfg!(target_os = "android") {
            return;
        }
        let mut state = self.state.lock();
        let WgpuAtlasTextures { queue, storage, .. } = &mut state.backend;
        for textures in [
            &mut storage.monochrome_textures,
            &mut storage.subpixel_textures,
        ] {
            // Keep a CPU copy only for the newest packed texture of each kind. An older one
            // still accepts single writes when a small tile fits in a freed gap.
            let mut newest = true;
            for texture in textures.textures.iter_mut().rev().flatten() {
                let Some(masks) = &mut texture.masks else {
                    continue;
                };
                masks.flush(queue, &texture.texture);
                if !newest {
                    texture.masks = None;
                }
                newest = false;
            }
        }
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub fn get_texture_info(&self, id: AtlasTextureId) -> Option<WgpuTextureInfo> {
        let state = self.state.lock();
        let texture = state.backend.storage.get(id)?;
        Some(WgpuTextureInfo {
            view: texture.view.clone(),
            generation: texture.generation,
        })
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub fn clear(&self) {
        self.state.lock().clear(|textures| {
            textures.dropped_textures |= textures.storage.has_live_textures();
            textures.storage = WgpuAtlasStorage::default();
            textures.uploads.clear();
        });
    }

    /// Handles device lost by clearing all textures and cached tiles.
    /// The atlas will lazily recreate textures as needed on subsequent frames.
    pub fn handle_device_lost(&self, context: &WgpuContext) {
        self.state.lock().clear(|textures| {
            textures.device = context.device.clone();
            textures.queue = context.queue.clone();
            textures.max_texture_size = textures.device.limits().max_texture_dimension_2d;
            textures.color_texture_format = context.color_texture_format();
            textures.storage = WgpuAtlasStorage::default();
            textures.uploads.clear();
            textures.belt = None;
            textures.dropped_textures = false;
            #[cfg(not(target_family = "wasm"))]
            {
                textures.reclaim_poll.lock().stopped = true;
                textures.reclaim_poll = Arc::new(Mutex::new(ReclaimPollState::default()));
            }
        });
    }
}

impl PlatformAtlas for WgpuAtlas {
    fn get_or_insert_svg_with(
        &self,
        key: gpui::RenderSvgParams,
        build: &mut dyn FnMut() -> Result<Option<gpui::SvgAlphaMask>>,
    ) -> Result<Option<gpui::AtlasEntry>> {
        self.state.lock().get_or_insert_svg_with(key, build)
    }

    fn max_texture_dimension(&self) -> DevicePixels {
        DevicePixels(self.state.lock().backend.max_texture_size as i32)
    }

    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.state.lock().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        Self::remove_from(&self.state, key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        #[cfg(not(target_family = "wasm"))]
        let reclaim_targets = {
            let mut state = self.state.lock();
            let dropped_before = state.backend.dropped_texture_count;
            state.remove_where(predicate);
            (state.backend.dropped_texture_count != dropped_before).then(|| {
                (
                    Arc::clone(&state.backend.device),
                    Arc::clone(&state.backend.queue),
                    Arc::clone(&state.backend.reclaim_poll),
                )
            })
        };
        #[cfg(target_family = "wasm")]
        self.state.lock().remove_where(predicate);
        #[cfg(not(target_family = "wasm"))]
        if let Some((device, queue, reclaim_poll)) = reclaim_targets {
            match device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => {}
                Ok(_) => Self::schedule_reclaim_poll_with(device, queue, reclaim_poll),
                Err(error) => log::debug!("wgpu atlas remove_where poll skipped: {error}"),
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.lock().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}

impl AtlasBackend for WgpuAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let tile = self
            .allocate(size, kind, is_image)
            .context("failed to allocate")?;
        self.upload_texture(tile, bytes);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        // Another image can take the tile over before the next frame.
        self.uploads
            .retain(|upload| upload.tile.texture_id != id || upload.tile.tile_id != tile.tile_id);
        let Some(texture_slot) = self.storage[id.kind].textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                self.dropped_textures = true;
                self.dropped_texture_count = self.dropped_texture_count.wrapping_add(1);
                self.storage[id.kind]
                    .free_list
                    .push(texture.id.index as usize);
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.storage
            .get(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl WgpuAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Option<AtlasTile> {
        let max_texture_size = self.max_texture_size as i32;
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width.0 > max_texture_size
            || size.height.0 > max_texture_size
        {
            return None;
        }
        let dedicated = is_dedicated_size(size);
        if !dedicated {
            let textures = &mut self.storage[texture_kind];

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image);
        texture.allocate(size)
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> &mut WgpuAtlasTexture {
        let max_texture_size = self.max_texture_size as i32;
        let max_atlas_size = Size {
            width: DevicePixels(max_texture_size),
            height: DevicePixels(max_texture_size),
        };

        let size = if dedicated {
            min_size.min(&max_atlas_size)
        } else {
            DEFAULT_ATLAS_SIZE.min(&max_atlas_size)
        };
        let format = match kind {
            AtlasTextureKind::Monochrome => wgpu::TextureFormat::R8Unorm,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };
        let bytes_per_pixel = match format {
            wgpu::TextureFormat::R8Unorm => 1usize,
            _ => 4usize,
        };
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel);

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // Phone drivers pay for a staging allocation on every write, so glyph tiles gather in
        // a CPU copy and go up together in `WgpuAtlas::flush_masks`.
        let masks = (cfg!(target_os = "android")
            && !dedicated
            && !is_image
            && kind != AtlasTextureKind::Polychrome)
            .then(|| MaskPixels::new(size, bytes_per_pixel));

        let texture_list = &mut self.storage[kind];
        let index = texture_list.free_list.pop();
        let generation = self.next_texture_generation;
        self.next_texture_generation = self.next_texture_generation.wrapping_add(1);

        let atlas_texture = WgpuAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            generation,
            dedicated,
            is_image,
            byte_size,
            allocator: AtlasAllocator::new(device_size_to_etagere(size)),
            format,
            texture,
            view,
            masks,
            live_atlas_keys: 0,
        };

        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list
                .textures
                .get_mut(ix)
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list
                .textures
                .last_mut()
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        }
    }

    /// Stages a tile for the next submission. Android batches packed glyphs until flush.
    fn upload_texture(&mut self, tile: AtlasTile, bytes: &[u8]) {
        let (id, bounds) = (tile.texture_id, tile.bounds);
        let Some(texture) = self.storage[id.kind]
            .textures
            .get_mut(id.index as usize)
            .and_then(Option::as_mut)
        else {
            return;
        };
        let data = swizzle_upload_data(bytes, texture.format);
        if let Some(masks) = &mut texture.masks {
            masks.write(bounds, &data);
            return;
        }

        if cfg!(any(target_os = "android", test)) && texture.is_image {
            let texture = texture.texture.clone();
            if self.stage(tile, texture.clone(), &data).is_none() {
                write_tile(&self.queue, &texture, bounds, &data);
            }
            return;
        }

        write_tile(&self.queue, &texture.texture, bounds, &data);
    }

    /// Puts an image into a buffer that is used again from frame to frame, for the next one to
    /// carry over. A page shown again can bring back a dozen covers in one frame, and
    /// `Queue::write_texture` takes new memory for each, which on a phone costs more than the
    /// copy. `None` when there is no memory for it.
    fn stage(&mut self, tile: AtlasTile, texture: wgpu::Texture, bytes: &[u8]) -> Option<()> {
        let rows = Rows::of(tile.bounds.size, bytes)?;
        let (belt, held) = self.belt.get_or_insert_with(|| {
            let device = wgpu::Device::clone(&self.device);
            (wgpu::util::StagingBelt::new(device, BELT_CHUNK), 0)
        });
        let alignment = wgpu::BufferSize::new(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT.into())?;
        let slice = belt.allocate(wgpu::BufferSize::new(rows.len() as u64)?, alignment);
        rows.write(bytes, &mut slice.get_mapped_range_mut().ok()?);
        *held += rows.len() as u64;
        self.uploads.push(Upload {
            tile,
            texture,
            buffer: slice.buffer().clone(),
            offset: slice.offset(),
            bytes_per_row: rows.padded as u32,
        });
        Some(())
    }
}

#[derive(Default)]
struct WgpuAtlasStorage {
    monochrome_textures: AtlasTextureList<WgpuAtlasTexture>,
    subpixel_textures: AtlasTextureList<WgpuAtlasTexture>,
    polychrome_textures: AtlasTextureList<WgpuAtlasTexture>,
}

impl ops::Index<AtlasTextureKind> for WgpuAtlasStorage {
    type Output = AtlasTextureList<WgpuAtlasTexture>;
    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
        }
    }
}

impl ops::IndexMut<AtlasTextureKind> for WgpuAtlasStorage {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
        }
    }
}

impl WgpuAtlasStorage {
    fn get(&self, id: AtlasTextureId) -> Option<&WgpuAtlasTexture> {
        self[id.kind]
            .textures
            .get(id.index as usize)
            .and_then(|t| t.as_ref())
    }

    fn has_live_textures(&self) -> bool {
        self.monochrome_textures
            .textures
            .iter()
            .any(Option::is_some)
            || self.subpixel_textures.textures.iter().any(Option::is_some)
            || self
                .polychrome_textures
                .textures
                .iter()
                .any(Option::is_some)
    }
}

/// The CPU copy of a mask texture, so tiles staged during a frame reach the GPU in one write
/// covering their union rather than one staging allocation each.
struct MaskPixels {
    bytes: Vec<u8>,
    stride: usize,
    pixel: usize,
    dirty: Option<Bounds<DevicePixels>>,
}

impl MaskPixels {
    fn new(size: Size<DevicePixels>, pixel: usize) -> Self {
        let stride = size.width.0 as usize * pixel;
        Self {
            bytes: vec![0; stride * size.height.0 as usize],
            stride,
            pixel,
            dirty: None,
        }
    }

    fn offset(&self, origin: Point<DevicePixels>) -> usize {
        origin.y.0 as usize * self.stride + origin.x.0 as usize * self.pixel
    }

    fn write(&mut self, bounds: Bounds<DevicePixels>, data: &[u8]) {
        let width = bounds.size.width.0 as usize * self.pixel;
        if width == 0 {
            return;
        }
        let start = self.offset(bounds.origin);
        for (row, src) in self.bytes[start..]
            .chunks_mut(self.stride)
            .zip(data.chunks_exact(width))
        {
            row[..width].copy_from_slice(src);
        }
        self.dirty = Some(self.dirty.map_or(bounds, |dirty| dirty.union(&bounds)));
    }

    fn flush(&mut self, queue: &wgpu::Queue, texture: &wgpu::Texture) {
        let Some(bounds) = self.dirty.take() else {
            return;
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: bounds.origin.x.0 as u32,
                    y: bounds.origin.y.0 as u32,
                    z: 0,
                },
                ..texture.as_image_copy()
            },
            &self.bytes[self.offset(bounds.origin)..],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.stride as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: bounds.size.width.0 as u32,
                height: bounds.size.height.0 as u32,
                depth_or_array_layers: 1,
            },
        );
    }
}

struct WgpuAtlasTexture {
    masks: Option<MaskPixels>,
    id: AtlasTextureId,
    generation: u64,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    allocator: AtlasAllocator,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    live_atlas_keys: u32,
}

impl WgpuAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            padding: 0,
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

/// Copies `data`, tightly packed, into the part of `texture` at `bounds`.
fn write_tile(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bounds: Bounds<DevicePixels>,
    data: &[u8],
) {
    let bytes_per_texel = texture.format().block_copy_size(None).unwrap_or(4);
    queue.write_texture(
        texel_origin(texture, bounds.origin),
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bounds.size.width.0 as u32 * bytes_per_texel),
            rows_per_image: None,
        },
        texel_extent(bounds.size),
    );
}

/// Where a copy into `texture` starts.
fn texel_origin(
    texture: &wgpu::Texture,
    origin: Point<DevicePixels>,
) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: wgpu::Origin3d {
            x: origin.x.0 as u32,
            y: origin.y.0 as u32,
            z: 0,
        },
        aspect: wgpu::TextureAspect::All,
    }
}

/// How much of a texture a tile of `size` covers.
fn texel_extent(size: Size<DevicePixels>) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: size.width.0 as u32,
        height: size.height.0 as u32,
        depth_or_array_layers: 1,
    }
}

/// How the rows of an image of four bytes a texel lie in a buffer a texture is filled from.
#[derive(Clone, Copy)]
struct Rows {
    /// The bytes of a row, and those from one row to the next.
    row: usize,
    padded: usize,
    count: usize,
}

impl Rows {
    /// `None` for an image that is empty or short of `size`.
    fn of(size: Size<DevicePixels>, bytes: &[u8]) -> Option<Self> {
        let row = size.width.0.max(0) as usize * 4;
        let count = size.height.0.max(0) as usize;
        let whole = row > 0 && count > 0 && bytes.len() >= row * count;
        whole.then_some(Self {
            row,
            padded: row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize),
            count,
        })
    }

    fn len(&self) -> usize {
        self.padded * self.count
    }

    fn write(&self, bytes: &[u8], mapped: &mut wgpu::BufferViewMut) {
        for (index, texels) in bytes.chunks_exact(self.row).take(self.count).enumerate() {
            let start = index * self.padded;
            mapped
                .slice(start..start + self.row)
                .copy_from_slice(texels);
        }
    }
}

/// Copies an image into a buffer of its own that a texture can be filled from, and returns it
/// with the bytes from one row to the next. `None` when the device has no memory for it or is
/// lost.
fn staged(
    device: &wgpu::Device,
    size: Size<DevicePixels>,
    bytes: &[u8],
) -> Option<(wgpu::Buffer, u32)> {
    let rows = Rows::of(size, bytes)?;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("atlas_upload"),
        size: rows.len() as u64,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::MAP_WRITE,
        mapped_at_creation: true,
    });
    rows.write(bytes, &mut buffer.slice(..).get_mapped_range_mut().ok()?);
    buffer.unmap();
    Some((buffer, rows.padded as u32))
}

fn swizzle_upload_data<'a>(bytes: &'a [u8], format: wgpu::TextureFormat) -> Cow<'a, [u8]> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm => {
            let mut data = bytes.to_vec();
            for pixel in data.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            Cow::Owned(data)
        }
        _ => Cow::Borrowed(bytes),
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::block_on;
    use gpui::{ImageId, RenderImageParams};
    use std::sync::Arc;

    #[test]
    fn disjoint_mask_tiles_preserve_rows_and_the_gap_between_writes() {
        let rect = |x, y, w, h| {
            Bounds::new(
                gpui::point(DevicePixels(x), DevicePixels(y)),
                gpui::size(DevicePixels(w), DevicePixels(h)),
            )
        };
        for pixel in [1, 4] {
            let mut masks = MaskPixels::new(rect(0, 0, 6, 4).size, pixel);
            masks.write(rect(1, 1, 2, 2), &vec![7; 4 * pixel]);
            masks.write(rect(5, 3, 1, 1), &vec![9; pixel]);
            assert_eq!(masks.dirty, Some(rect(1, 1, 5, 3)));
            let mut expected = vec![0; 24 * pixel];
            expected[7 * pixel..9 * pixel].fill(7);
            expected[13 * pixel..15 * pixel].fill(7);
            expected[23 * pixel..].fill(9);
            assert_eq!(masks.bytes, expected);
        }
    }

    fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let (_, _, device, queue) = test_device(None)?;
        Ok((Arc::new(device), Arc::new(queue)))
    }

    fn test_device(
        max_texture_size: Option<u32>,
    ) -> anyhow::Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
        block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
            let mut required_limits = wgpu::Limits::downlevel_defaults()
                .using_resolution(adapter.limits())
                .using_alignment(adapter.limits());
            if let Some(limit) = max_texture_size {
                required_limits.max_texture_dimension_2d = limit;
            }
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("wgpu_atlas_test_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    default_queue: wgpu::QueueDescriptor::default(),
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
            Ok((instance, adapter, device, queue))
        })
    }

    #[test]
    fn device_replacement_updates_texture_limit() -> anyhow::Result<()> {
        let context = |limit| -> anyhow::Result<_> {
            let (instance, adapter, device, queue) = test_device(Some(limit))?;
            Ok(WgpuContext::from_native_adapter_and_device(
                instance,
                adapter,
                device,
                queue,
                false,
                wgpu::TextureFormat::Bgra8Unorm,
            ))
        };
        let small = context(1024)?;
        let large = context(2048)?;
        let atlas = WgpuAtlas::from_context(&small);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1025),
            height: DevicePixels(1),
        };
        let insert = || {
            atlas.get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Owned(vec![0; 1025 * 4]))))
            })
        };

        assert!(insert().is_err());
        atlas.handle_device_lost(&large);
        assert!(insert()?.is_some());
        atlas.handle_device_lost(&small);
        assert!(insert().is_err());
        Ok(())
    }

    #[test]
    fn remove_deallocates_tile_space_for_reuse() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let medium = Size {
            width: DevicePixels(500),
            height: DevicePixels(500),
        };

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let keeper_key = make_key(1);
        let medium_key_a = make_key(2);
        let medium_key_b = make_key(3);
        let medium_key_c = make_key(4);

        let keeper_tile = insert(keeper_key, small);
        let tile_a = insert(medium_key_a.clone(), medium);
        let tile_b = insert(medium_key_b, medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        atlas.remove(&medium_key_a);
        let tile_c = insert(medium_key_c, medium);
        assert_eq!(tile_c.texture_id, keeper_tile.texture_id);
        Ok(())
    }

    #[test]
    fn reused_texture_id_has_new_generation() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(700),
            height: DevicePixels(700),
        };
        let make_key = |image_id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey| {
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        size,
                        Cow::Owned(vec![0; size.width.0 as usize * size.height.0 as usize * 4]),
                    )))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let first_key = make_key(1);
        let first_tile = insert(first_key.clone());
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;
        atlas.remove(&first_key);
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = insert(make_key(2));
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("second texture should exist")?
            .generation;

        assert_eq!(second_tile.texture_id, first_tile.texture_id);
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn a_preloaded_image_is_found_and_a_dropped_one_forgotten() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = Arc::new(WgpuAtlas::new(
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let cover = |edge: u32| {
            let pixels = [1, 2, 3, 255].repeat((edge * edge) as usize);
            let frame = gpui::ImageFrame::from_bgra(edge, edge, pixels, Duration::ZERO)
                .expect("the pixels fill the image");
            Arc::new(RenderImage::from_frames([frame]))
        };
        let key = |image: &RenderImage| {
            AtlasKey::Image(RenderImageParams {
                image_id: image.id,
                frame_index: 0,
            })
        };
        // One that shares a texture, and one with a texture of its own.
        for edge in [96, 700] {
            let image = cover(edge);
            let decoder = std::thread::spawn({
                let (preload, image) = (atlas.preloader(), image.clone());
                move || preload(&image)
            });
            decoder.join().expect("the decoder ran");
            let tile = atlas
                .get_or_insert_with(key(&image), &mut || anyhow::bail!("it is there already"))?
                .expect("a tile");
            assert_eq!(tile.bounds.size, image.size(0));

            let dropped = key(&image);
            drop(image);
            atlas.preloader()(&cover(8));
            assert!(!atlas.contains(&dropped), "nothing can paint it any more");
        }
        Ok(())
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Bgra8Unorm).as_ref(),
            input.as_slice()
        );
    }

    #[test]
    fn swizzle_upload_data_converts_bgra_to_rgba() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Rgba8Unorm).as_ref(),
            &[0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]
        );
    }

    #[test]
    fn oversized_tiles_use_dedicated_exact_size_textures() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let small_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(2),
            frame_index: 0,
        });

        let wide_tile = atlas
            .get_or_insert_with(wide_key.clone(), &mut || {
                Ok(Some((wide, Cow::Owned(vec![0u8; 1400 * 300 * 4]))))
            })?
            .context("wide tile should be allocated")?;
        let small_tile = atlas
            .get_or_insert_with(small_key, &mut || {
                Ok(Some((small, Cow::Owned(vec![0u8; 32 * 32 * 4]))))
            })?
            .context("small tile should be allocated")?;

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        {
            let state = atlas.state.lock();
            let wide_texture = state
                .backend
                .storage
                .get(wide_tile.texture_id)
                .context("wide texture should exist")?;
            assert_eq!(wide_texture.texture.width(), 1400);
            assert_eq!(wide_texture.texture.height(), 300);
        }

        assert!(!atlas.take_dropped_textures());
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_info(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_info(small_tile.texture_id).is_some());
        assert!(atlas.take_dropped_textures());
        assert!(!atlas.take_dropped_textures());
        Ok(())
    }

    #[test]
    fn transient_and_small_keeper_cycles_do_not_fragment_pages() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
            let transient_size = Size {
                width: DevicePixels(transient_side),
                height: DevicePixels(transient_side),
            };
            let keeper_size = Size {
                width: DevicePixels(8),
                height: DevicePixels(8),
            };
            for step in 0..17 {
                let transient_key = make_key(base_id + step * 2);
                let keeper_key = make_key(base_id + step * 2 + 1);
                insert(transient_key.clone(), transient_size);
                insert(keeper_key, keeper_size);
                atlas.remove(&transient_key);
            }
        }

        let live_polychrome_textures = atlas
            .state
            .lock()
            .backend
            .storage
            .polychrome_textures
            .textures
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        assert_eq!(live_polychrome_textures, 1);
        Ok(())
    }

    #[test]
    fn tiny_tile_churn_does_not_overlap_live_tile() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let total = 65_535usize;
        let tiny = Size {
            width: DevicePixels(1),
            height: DevicePixels(1),
        };
        let mut tiles = Vec::with_capacity(total);
        for index in 0..total {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(index + 1),
                frame_index: 0,
            });
            let tile = atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((tiny, Cow::Borrowed(&[0u8, 0, 0, 255]))))
                })?
                .context("tiny tile should be allocated")?;
            tiles.push(tile);
        }

        let keeper_tile = *tiles.last().context("keeper tile should exist")?;
        for index in 0..(total - 1) {
            atlas.remove(&AtlasKey::Image(RenderImageParams {
                image_id: ImageId(index + 1),
                frame_index: 0,
            }));
        }

        let replacement = atlas
            .get_or_insert_with(
                AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(total + 1),
                    frame_index: 0,
                }),
                &mut || Ok(Some((tiny, Cow::Borrowed(&[255u8, 0, 0, 255])))),
            )?
            .context("replacement tile should be allocated")?;

        if replacement.texture_id == keeper_tile.texture_id {
            assert_ne!(replacement.bounds.origin, keeper_tile.bounds.origin);
        }

        let mono_size = Size {
            width: DevicePixels(1),
            height: DevicePixels(8),
        };
        let mono_bytes = [255u8; 8];
        let mut mono_tiles = Vec::with_capacity(total);
        for index in 0..total {
            let key = AtlasKey::Svg(gpui::RenderSvgParams {
                path: gpui::SharedString::from(format!("g{index}")),
                size: mono_size,
            });
            let tile = atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((mono_size, Cow::Borrowed(&mono_bytes))))
                })?
                .context("monochrome tile should be allocated")?;
            mono_tiles.push(tile);
        }

        let mono_keeper = *mono_tiles.last().context("mono keeper should exist")?;
        for index in 0..(total - 1) {
            atlas.remove(&AtlasKey::Svg(gpui::RenderSvgParams {
                path: gpui::SharedString::from(format!("g{index}")),
                size: mono_size,
            }));
        }

        let mono_replacement = atlas
            .get_or_insert_with(
                AtlasKey::Svg(gpui::RenderSvgParams {
                    path: gpui::SharedString::from("g_replacement"),
                    size: mono_size,
                }),
                &mut || Ok(Some((mono_size, Cow::Borrowed(&mono_bytes)))),
            )?
            .context("monochrome replacement should be allocated")?;

        if mono_replacement.texture_id == mono_keeper.texture_id {
            assert_ne!(mono_replacement.bounds.origin, mono_keeper.bounds.origin);
        }
        Ok(())
    }

    #[test]
    fn clear_reports_glyphs_invalidated_once() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        assert!(!atlas.take_glyphs_invalidated());
        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        Ok(())
    }
}
