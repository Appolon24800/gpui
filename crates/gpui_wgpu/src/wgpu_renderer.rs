use crate::damage::{self, Damage, Rect};
use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use collections::FxHashMap;
use gpui::{
    AtlasTextureId, BLUR_LEVELS, BlurPasses, Bounds, DEPTH_PREPASS, DevicePixels, GAUSSIAN_REACH,
    GpuSpecs, LayerEffect, PaintedPath, PrimitiveBatch, Pyramid, ScaledPixels, Scene, ShaderId,
    Size, get_gamma_correction_ratios, point, quad_depth, quad_depth_scale, size,
};
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::cell::{Cell, RefCell};
use std::hash::{Hash as _, Hasher};
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INITIAL_INSTANCE_DATA_SIZE: u64 = 2 * 1024 * 1024;

/// How long the instance data watches its peak use before deciding whether to shrink.
const INSTANCE_DATA_SETTLE: Duration = Duration::from_secs(5);

/// How long an offscreen target may go unused before its memory is given back. A frame with a
/// blur, layer or path on screen touches its targets every time, so only targets that nothing
/// on screen draws through are released. A phone keeps them much longer: mapping a target again
/// costs a mobile driver a few milliseconds, and a player with blurred layers needs about
/// twenty, so the first frame after they went would pay half a frame's budget and more. The
/// platform gives them back at once when the window goes to the background or the system runs
/// short of memory, through [`WgpuRenderer::release_offscreen_targets`].
const IDLE_RELEASE: Duration = match cfg!(target_os = "android") {
    true => Duration::from_secs(600),
    false => Duration::from_secs(2),
};

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, so it gets its own variants.
const SUBPIXEL_STORAGE_BUFFER_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

/// How custom shaders read their instances on WebGL2, in place of the storage buffer transport.
const CUSTOM_SHADER_WEBGL_TRANSPORT: &str = include_str!("custom_shader_webgl.wgsl");

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    pad: u32,
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// The globals a custom shader's prelude reads, as its `GpuiShaderGlobals` declares them. They
/// live apart from [`GlobalParams`], so a change to the renderer's own globals cannot shift what
/// a custom shader reads.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderGlobals {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    backdrops: wgpu::RenderPipeline,
    backdrop_punch: wgpu::RenderPipeline,
    gaussian: wgpu::RenderPipeline,
    pyramid_down: wgpu::RenderPipeline,
    pyramid_up: wgpu::RenderPipeline,
    blit: wgpu::RenderPipeline,
    /// Clears what the pass is scissored to, for the damage of a frame drawn over the last one.
    clear: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    moved: wgpu::RenderPipeline,
    masked: wgpu::RenderPipeline,
    /// Composites a layer blurred across only, running the gaussian down on the way.
    blurred: wgpu::RenderPipeline,
    quads: wgpu::RenderPipeline,
    opaque_quads: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_tiles: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    /// The same glyphs for when they land in an offscreen layer rather than the frame; see
    /// `fs_subpixel_sprite_layered`.
    subpixel_sprites_layered: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    #[allow(dead_code)]
    surfaces: wgpu::RenderPipeline,
    /// The colour target custom shader pipelines are created against, the same as quads draw to.
    custom_target: wgpu::ColorTargetState,
    /// A pipeline per custom shader, created the first time a frame draws it. A shader that
    /// failed to compile is kept as `None`, so it is not compiled again every frame.
    custom: FxHashMap<ShaderId, Option<wgpu::RenderPipeline>>,
    premultiplied_alpha: bool,
}

/// One frame allocation of instance data, ready to bind.
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. The
    /// bind group covers the whole instance buffer or texture, so the shader
    /// indexes it absolutely and draws must offset their instance (or vertex)
    /// ranges by this value.
    first_instance: u32,
}

/// Bind groups over the whole instance data. Every draw of a frame shares them and picks its
/// records by instance index, so they are created only when the instance data is replaced
/// rather than once per primitive kind and layer on every frame.
struct InstanceBindGroups {
    instances: wgpu::BindGroup,
    path_tiles: wgpu::BindGroup,
}

struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame.
struct InstanceAllocation {
    first_instance: u32,
}

struct InstanceBindings {
    backdrops: InstanceBinding,
    quads: InstanceBinding,
    shaders: InstanceBinding,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    shader_globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    surfaces: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    shader_globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    instance_bind_groups: InstanceBindGroups,
    filter_targets: FilterTargets,
    /// The texture bind group of each offscreen target a pass has sampled, kept until any
    /// target is released, so a blurred or layered frame creates none of them anew.
    filter_bind_groups: RefCell<FxHashMap<wgpu::TextureView, wgpu::BindGroup>>,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct MaskParams {
    source_bounds: [f32; 4],
    fade_bounds: [f32; 4],
    transform_origin: [f32; 2],
    translation: [f32; 2],
    scale: f32,
    fade_top: f32,
    fade_bottom: f32,
    fade_left: f32,
    fade_right: f32,
    pad: f32,
    /// The bounds the layer is clipped to in source coordinates, rounded by `corners`.
    clip: [f32; 4],
    /// The corner radii of `clip` from the top left clockwise. All zero leaves the layer
    /// unclipped.
    corners: [f32; 4],
    /// How far the corners of `clip` are smoothed towards a squircle.
    corner_smoothing: f32,
    /// How much of the layer shows, applied to it as a whole.
    opacity: f32,
    /// Frame coordinates of the first pixel in a cropped blur.
    texture_origin: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BlurParams {
    /// Gaussian axis, or the destination origin for an upsample.
    direction: [f32; 2],
    radius: f32,
    /// How many times the texture the pass reads is halved, which tells it how much of that
    /// texture holds the frame.
    level: u32,
}

/// How deeply filtered layers can nest before the innermost ones stop being filtered. Each depth
/// keeps one offscreen target, made the first time a frame nests that deep.
const LAYER_DEPTH: usize = 8;

/// Compiles a custom shader's pipeline into `target`, drawing with the given layouts.
fn compile_custom_pipeline(
    device: &wgpu::Device,
    shader_globals: &wgpu::BindGroupLayout,
    instances: &wgpu::BindGroupLayout,
    target: &wgpu::ColorTargetState,
    transport: &str,
    program: &gpui::ShaderProgram,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&program.label),
        source: wgpu::ShaderSource::Wgsl(program.compose(transport).into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&program.label),
        bind_group_layouts: &[Some(shader_globals), Some(instances)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&program.label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(gpui::SHADER_VERTEX_ENTRY),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(gpui::SHADER_FRAGMENT_ENTRY),
            targets: &[Some(target.clone())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The least time between two wakes, so a touch that starts and lifts within a frame wakes the
/// GPU once.
const GPU_WAKE_SPACING: Duration = Duration::from_millis(8);

/// Lets a touch wake the GPU with a clear of one texel, so the frame that follows finds it up
/// rather than waiting on it. See [`gpui::set_gpu_wake`].
fn register_gpu_wake(device: &wgpu::Device, queue: &wgpu::Queue) {
    let device = device.clone();
    let queue = queue.clone();
    let texel = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_wake"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let last = std::sync::Mutex::new(None::<Instant>);
    gpui::set_gpu_wake(Some(Box::new(move || {
        let now = Instant::now();
        let mut last = last.lock().unwrap_or_else(|error| error.into_inner());
        if last.is_some_and(|at| now.duration_since(at) < GPU_WAKE_SPACING) {
            return;
        }
        *last = Some(now);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_wake"),
        });
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gpu_wake"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texel,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            ..Default::default()
        }));
        queue.submit(std::iter::once(encoder.finish()));
    })));
}

/// How many filtered layers the cache keeps between frames.
const BLURRED_LAYERS_KEPT: usize = 8;

/// How many frames the GPU timer can have in flight at once.
const GPU_TIMER_SLOTS: usize = 4;

/// Times each frame on the GPU for frame stats: a timestamp before the frame's first command and
/// one after its last, read back a few frames later so the CPU never waits on them.
struct GpuTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    slots: [GpuTimerSlot; GPU_TIMER_SLOTS],
    next: usize,
    period: f32,
}

struct GpuTimerSlot {
    readback: wgpu::Buffer,
    /// Set once the readback is mapped and holds the frame's two timestamps.
    mapped: Arc<std::sync::atomic::AtomicBool>,
    /// Whether a frame wrote into this slot and its readback has not been read yet.
    pending: bool,
}

impl GpuTimer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu_timer"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * GPU_TIMER_SLOTS as u32,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_timer_resolved"),
            size: wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT * GPU_TIMER_SLOTS as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = std::array::from_fn(|_| GpuTimerSlot {
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu_timer_readback"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            mapped: Arc::default(),
            pending: false,
        });
        Self {
            queries,
            resolved,
            slots,
            next: 0,
            period: queue.get_timestamp_period(),
        }
    }

    /// Records any finished frames, then claims the next slot for this frame, or `None` when
    /// that slot is still waiting on the GPU.
    fn begin(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<usize> {
        for slot in &mut self.slots {
            if slot.pending && slot.mapped.load(std::sync::atomic::Ordering::Acquire) {
                let ticks: Option<[u64; 2]> = slot
                    .readback
                    .slice(..)
                    .get_mapped_range()
                    .ok()
                    .map(|view| bytemuck::pod_read_unaligned(&view[..16]));
                slot.readback.unmap();
                slot.mapped
                    .store(false, std::sync::atomic::Ordering::Release);
                slot.pending = false;
                if let Some([start, end]) = ticks {
                    let nanos = end.saturating_sub(start) as f64 * self.period as f64;
                    gpui::frame_stats::record_gpu(Duration::from_nanos(nanos as u64));
                }
            }
        }
        let index = self.next;
        if self.slots[index].pending {
            return None;
        }
        self.next = (index + 1) % GPU_TIMER_SLOTS;
        encoder.write_timestamp(&self.queries, 2 * index as u32);
        Some(index)
    }

    /// Stamps the end of the frame in `index` and copies both stamps out for reading.
    fn end(&mut self, encoder: &mut wgpu::CommandEncoder, index: usize) {
        let start = 2 * index as u32;
        encoder.write_timestamp(&self.queries, start + 1);
        let offset = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT * index as u64;
        encoder.resolve_query_set(&self.queries, start..start + 2, &self.resolved, offset);
        encoder.copy_buffer_to_buffer(&self.resolved, offset, &self.slots[index].readback, 0, 16);
    }

    /// Asks for the frame in `index` to be read back once the GPU is done with it.
    fn submitted(&mut self, index: usize) {
        let slot = &mut self.slots[index];
        slot.pending = true;
        let mapped = slot.mapped.clone();
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_ok() {
                    mapped.store(true, std::sync::atomic::Ordering::Release);
                }
            });
    }
}

/// A layer kept from an earlier frame, blurred or, when the frame holds it, as it was drawn. A
/// frame that draws the same layer again, the same primitives under the same blur and clip,
/// composites this instead of drawing the layer offscreen and blurring it, which spares it every
/// pass the layer costs. A sheet of lyrics whose verses are each blurred by their own amount
/// redraws only the verse being sung, and a field that steps a few times a second is drawn only
/// on the frames it steps.
struct BlurredLayer {
    /// A hash of what the layer drew, its blur and where it was clipped.
    key: u64,
    /// The finished image, cropped to the area sampled by the composite when possible.
    image: Scratch,
    origin: [f32; 2],
    /// The last frame that drew or composited it.
    frame: u64,
    /// When that frame was drawn.
    used: Instant,
}

/// An offscreen render target that is created the first time a frame needs it and released
/// once it has gone `IDLE_RELEASE` without use.
struct Scratch {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    used: Instant,
}

impl Scratch {
    fn new(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        sample_count: u32,
        usage: wgpu::TextureUsages,
        now: Instant,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            used: now,
        }
    }

    /// Hands out the view and marks the target as in use for the frame drawn at `now`.
    fn touch(&mut self, now: Instant) -> wgpu::TextureView {
        self.used = now;
        self.view.clone()
    }
}

/// One of the offscreen targets filters draw through.
#[derive(Clone, Copy)]
enum FilterTarget {
    /// The accumulated background of all open layers before a backdrop samples it.
    Backdrop,
    /// The frame itself, drawn offscreen so a backdrop can sample what lies under it.
    Frame,
    /// The target a filtered layer is drawn into, by nesting depth.
    Layer(usize),
    /// One blur level, the frame's size halved as many times as its index and rounded up, so the
    /// last texel of a level can hang past the frame's edge. Level zero holds a finished blur.
    Level(usize),
    /// Where a gaussian keeps its pass across before the pass down.
    Scratch,
    /// Where the gaussian at the deepest level of a pyramid keeps its pass across, at that
    /// level's size.
    Spread(usize),
}

impl FilterTarget {
    /// How many times smaller than the frame the target is on each side.
    fn shrink(self) -> u32 {
        match self {
            Self::Level(level) | Self::Spread(level) => 1 << level,
            Self::Frame | Self::Layer(_) | Self::Scratch | Self::Backdrop => 1,
        }
    }

    fn label(self) -> String {
        match self {
            Self::Backdrop => "backdrop_source".into(),
            Self::Frame => "backdrop_frame".into(),
            Self::Layer(depth) => format!("filter_layer_{depth}"),
            Self::Level(level) => format!("blur_{level}"),
            Self::Scratch => "blur_scratch".into(),
            Self::Spread(level) => format!("blur_spread_{level}"),
        }
    }
}

/// Offscreen targets used to blur and mask what has already been drawn. Each one is allocated
/// the first time a frame draws through it, so a frame with one shallow blur pays for the
/// targets it touches rather than for every depth and level.
#[derive(Default)]
struct FilterTargets {
    frame: Option<Scratch>,
    backdrop: Option<Scratch>,
    layers: [Option<Scratch>; LAYER_DEPTH],
    levels: [Option<Scratch>; BLUR_LEVELS + 1],
    spreads: [Option<Scratch>; BLUR_LEVELS + 1],
    scratch: Option<Scratch>,
}

impl FilterTargets {
    fn slot(&mut self, target: FilterTarget) -> &mut Option<Scratch> {
        match target {
            FilterTarget::Backdrop => &mut self.backdrop,
            FilterTarget::Frame => &mut self.frame,
            FilterTarget::Layer(depth) => &mut self.layers[depth],
            FilterTarget::Level(level) => &mut self.levels[level],
            FilterTarget::Scratch => &mut self.scratch,
            FilterTarget::Spread(level) => &mut self.spreads[level],
        }
    }

    fn slots(&mut self) -> impl Iterator<Item = &mut Option<Scratch>> {
        std::iter::once(&mut self.frame)
            .chain(std::iter::once(&mut self.backdrop))
            .chain(self.layers.iter_mut())
            .chain(self.levels.iter_mut())
            .chain(self.spreads.iter_mut())
            .chain(std::iter::once(&mut self.scratch))
    }
}

impl WgpuResources {
    fn invalidate_intermediate_textures(&mut self) {
        self.filter_bind_groups.get_mut().clear();
        for slot in self.filter_targets.slots() {
            if let Some(scratch) = slot.take() {
                scratch.texture.destroy();
            }
        }
    }

    /// Drops every offscreen target that no frame has drawn through within `IDLE_RELEASE` of
    /// `now`. Called after the frame is submitted, so a target the frame used is never idle.
    fn release_targets_idle_at(&mut self, now: Instant) {
        let mut released = Vec::new();
        for slot in self.filter_targets.slots() {
            if slot
                .as_ref()
                .is_some_and(|scratch| now.duration_since(scratch.used) >= IDLE_RELEASE)
                && let Some(scratch) = slot.take()
            {
                released.push(scratch.view);
            }
        }
        for view in released {
            self.filter_bind_groups.borrow_mut().remove(&view);
        }
    }

    /// Lets go of every offscreen target, drawn through a moment ago or not.
    fn release_targets(&mut self) {
        self.invalidate_intermediate_textures();
    }
}

struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Arc<WgpuAtlas>,
    shader_globals_offset: u64,
    gamma_offset: u64,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    /// Instance records written since the last upload, starting at `instance_upload_start`
    /// in the instance buffer. They go up in one `write_buffer` before the frame is
    /// submitted, since wgpu stages every `write_buffer` call in a buffer of its own.
    instance_upload: Vec<u8>,
    instance_upload_start: u64,
    /// What the instance buffer holds from `uploaded_start` on, as the last upload left it. Only
    /// the blocks of a frame's records that differ from it are sent, since most of a frame's
    /// primitives are those of the frame before.
    uploaded: Vec<u8>,
    uploaded_start: u64,
    /// Times frames on the GPU while frame stats are on and the device can.
    gpu_timer: Option<GpuTimer>,
    /// The targets layers drawn ahead of the frame are drawn into, one per layer, kept for the
    /// next frame while it draws as many.
    prerender_targets: Vec<Scratch>,
    /// How many registered custom shaders have been handed to [`Self::precompile_custom_shaders`].
    shaders_seen: u32,
    /// Custom shaders compiling in the background, by id.
    precompiling: FxHashMap<ShaderId, std::thread::JoinHandle<wgpu::RenderPipeline>>,
    /// Blurred layers kept from the last frame, see [`BlurredLayer`].
    blurred_layers: Vec<BlurredLayer>,
    /// Counts recorded frames, so a kept layer knows whether this frame has used it.
    frame_count: u64,
    /// The most instance data any frame has written since `instance_data_window` began.
    instance_data_peak: u64,
    instance_data_window: Instant,
    uses_texture_instance_data: bool,
    /// When the frame being recorded started, which stamps every offscreen target it touches.
    frame_time: Instant,
    /// The size of the target the frame being recorded draws into. Offscreen targets match it,
    /// so they are dropped whenever it changes.
    frame_size: (u32, u32),
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    adapter_info: wgpu::AdapterInfo,
    depth_texture: Option<DepthTexture>,
    /// The format of the frame, which the offscreen filter targets share.
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    /// Whether frames are drawn into a kept copy of the last one, redrawing only what changed.
    /// On for windows unless `GPUI_DAMAGE=0`.
    tracks_damage: bool,
    /// Compares each frame with the last, see [`damage`].
    damage: damage::Tracker,
    /// The colour the kept copy of the frame was cleared to.
    cleared: Option<wgpu::Color>,
    /// Whether every frame drawn from its damage is checked against the same frame drawn whole,
    /// see [`Self::check_damage`].
    checks_damage: bool,
    /// Whether the frame being recorded is that whole frame.
    checking: bool,
    /// Frames checked, and of those the ones that differed.
    checked: (u64, u64),
    /// The scissor the pass being recorded was begun with, which a draw that scissors itself
    /// restores afterwards.
    pass_scissor: Cell<[u32; 4]>,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    /// A frame that `draw_held` rendered and submitted but has not presented. It is declared
    /// before `state` so it drops before the surface it came from.
    held_frame: Option<wgpu::SurfaceTexture>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Arc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            // Fall back to the display handle already provided via InstanceDescriptor::display.
            raw_display_handle: None,
            raw_window_handle: window_handle.as_raw(),
        };

        // Use the existing context's instance if available, otherwise create a new one.
        // The surface must be created with the same instance that will be used for
        // adapter selection, otherwise wgpu will panic.
        let instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone())
            .unwrap_or_else(|| WgpuContext::instance(Some(Box::new(window.clone()))));

        // Safety: The caller guarantees that the window handle is valid for the
        // lifetime of this renderer. In practice, the RawWindow struct is created
        // from the native window handles and the surface is dropped before the window.
        let surface = unsafe {
            instance
                .create_surface_unsafe(target)
                .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = ctx_ref.is_none();
        let context = match ctx_ref.as_mut() {
            Some(context) => {
                context.check_compatible_with_surface(&surface)?;
                context
            }
            None => ctx_ref.insert(WgpuContext::new(
                instance,
                &surface,
                &config,
                compositor_gpu,
            )?),
        };

        let atlas = Arc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let preferred_formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let surface_format = preferred_formats
            .iter()
            .find(|f| surface_caps.formats.contains(f))
            .copied()
            .or_else(|| {
                surface_caps
                    .formats
                    .iter()
                    .find(|format| !format.has_srgb_suffix())
                    .copied()
            })
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        // A frame drawn offscreen is copied into the window where the surface allows it, which
        // spares the window a render pass, and with it a framebuffer per frame: the swapchain
        // hands out a new view every frame, so that framebuffer can never be reused.
        let copy = surface_caps.usages & wgpu::TextureUsages::COPY_DST;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | copy,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Arc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context, so only configure it here when that did not happen.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = surface_config.format;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        if cfg!(target_os = "android") {
            register_gpu_wake(&context.device, &context.queue);
        }
        let mut core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);
        core.tracks_damage = !core.uses_texture_instance_data
            && std::env::var_os("GPUI_DAMAGE").is_none_or(|value| value != "0");
        core.checks_damage =
            core.tracks_damage && std::env::var_os("GPUI_DAMAGE_VERIFY").is_some_and(|v| v == "1");

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            held_frame: None,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });
        let shader_globals = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_globals_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ShaderGlobals>() as u64),
                },
                count: None,
            }],
        });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let surfaces = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfaces_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SurfaceParams>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            shader_globals,
            instances,
            path_tiles,
            texture,
            surfaces,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        dual_source_blending: bool,
        uses_texture_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/zed/issues",
                device.features(),
            );
        }
        let dual_source_blending = dual_source_blending && device_has_feature;

        let (shader_source, subpixel_shader_source) = if uses_texture_instance_data {
            (WEBGL_SHADERS, SUBPIXEL_WEBGL_SHADERS)
        } else {
            (STORAGE_BUFFER_SHADERS, SUBPIXEL_STORAGE_BUFFER_SHADERS)
        };
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_shaders"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let subpixel_shader_module = if dual_source_blending {
            Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_subpixel_shaders"),
                source: wgpu::ShaderSource::Wgsl(subpixel_shader_source.into()),
            }))
        } else {
            None
        };

        let premultiplied_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let blend_mode = if premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        // Offscreen layers and the frame itself are drawn onto a transparent clear, so what they
        // hold is already premultiplied however the surface wants its colours.
        let premultiplied_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               depth_write_enabled: bool,
                               module: &wgpu::ShaderModule| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: DEPTH_PREPASS.then(|| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        // A backdrop mixes the blurred copy into what it covers instead of laying it over:
        // the punch pass scales the destination by `1 - k` and the draw over it adds
        // `blurred * k`. Laying it over cost a see-through window its transparency, since a
        // copy of alpha `a` over the same `a` leaves `a + a(1 - a)`.
        let backdrop_punch_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let backdrop_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let backdrop_punch = create_pipeline(
            "backdrop_punch",
            "vs_backdrop",
            "fs_backdrop_punch",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(backdrop_punch_target)],
            false,
            &shader_module,
        );

        let backdrops = create_pipeline(
            "backdrops",
            "vs_backdrop",
            "fs_backdrop",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(backdrop_target)],
            false,
            &shader_module,
        );

        let opaque_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };

        let gaussian = create_pipeline(
            "gaussian",
            "vs_blur",
            "fs_gaussian",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let pyramid_down = create_pipeline(
            "pyramid_down",
            "vs_blur",
            "fs_pyramid_down",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let pyramid_up = create_pipeline(
            "pyramid_up",
            "vs_blur",
            "fs_pyramid_up",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let blit = create_pipeline(
            "blit",
            "vs_blur",
            "fs_blit",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        // Writes the blend constant, the frame's clear colour, over whatever was there.
        let constant = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::Zero,
            operation: wgpu::BlendOperation::Add,
        };
        let clear = create_pipeline(
            "clear",
            "vs_blur",
            "fs_clear",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                blend: Some(wgpu::BlendState {
                    color: constant,
                    alpha: constant,
                }),
                ..opaque_target
            })],
            false,
            &shader_module,
        );

        let composite = create_pipeline(
            "composite",
            "vs_mask",
            "fs_mask_copy",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let moved = create_pipeline(
            "moved",
            "vs_mask",
            "fs_mask_moved",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let masked = create_pipeline(
            "masked",
            "vs_mask",
            "fs_mask",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let blurred = create_pipeline(
            "blurred",
            "vs_mask",
            "fs_mask_gaussian",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target)],
            false,
            &shader_module,
        );

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let opaque_quads = create_pipeline(
            "opaque_quads",
            "vs_opaque_quad",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            true,
            &shader_module,
        );

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let path_tiles = create_pipeline(
            "path_tiles",
            "vs_path_tile",
            "fs_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_mono_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                false,
                subpixel_module,
            ))
        } else {
            None
        };

        let subpixel_sprites_layered = subpixel_shader_module.as_ref().map(|subpixel_module| {
            create_pipeline(
                "subpixel_sprites_layered",
                "vs_mono_sprite",
                "fs_subpixel_sprite_layered",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(color_target.clone())],
                false,
                subpixel_module,
            )
        });

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let surfaces = create_pipeline(
            "surfaces",
            "vs_surface",
            "fs_surface",
            &layouts.globals,
            &layouts.surfaces,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        WgpuPipelines {
            backdrops,
            backdrop_punch,
            gaussian,
            pyramid_down,
            pyramid_up,
            blit,
            clear,
            composite,
            moved,
            masked,
            blurred,
            quads,
            opaque_quads,
            shadows,
            path_tiles,
            underlines,
            mono_sprites,
            subpixel_sprites,
            subpixel_sprites_layered,
            poly_sprites,
            surfaces,
            custom_target: color_target,
            custom: FxHashMap::default(),
            premultiplied_alpha,
        }
    }

    /// Begins a pass into `view` with `globals` bound, since draws inside a pass leave the
    /// globals to it.
    /// The pass is scissored to `need`, what the target has to hold this frame, or left whole for
    /// `None`.
    fn resume_pass<'a>(
        &self,
        encoder: &'a mut wgpu::CommandEncoder,
        label: &str,
        view: &wgpu::TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
        need: Option<Rect>,
    ) -> wgpu::RenderPass<'a> {
        gpui::frame_stats::count_pass();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        self.restrict(&mut pass, need);
        pass
    }

    /// Scissors the pass in hand to `need`, or to the whole target for `None`, and remembers it
    /// for draws that scissor themselves to put back.
    fn restrict(&self, pass: &mut wgpu::RenderPass<'_>, need: Option<Rect>) {
        let frame = Rect::frame(self.frame_size);
        let [left, top, width, height] = need.map_or(frame, |need| need.intersect(frame)).scissor();
        pass.set_scissor_rect(left, top, width, height);
        self.pass_scissor.set([left, top, width, height]);
    }

    /// A bounds rectangle as a scissor for a target shrunk by the given factor.
    fn scissor(&self, bounds: Bounds<ScaledPixels>, shrink: u32) -> [u32; 4] {
        let (width, height) = shrunk(self.frame_size, shrink);
        let (width, height) = (width as f32, height as f32);
        let shrink = shrink as f32;
        let left = (bounds.origin.x.0 / shrink).floor().clamp(0., width);
        let top = (bounds.origin.y.0 / shrink).floor().clamp(0., height);
        let right = ((bounds.origin.x.0 + bounds.size.width.0) / shrink)
            .ceil()
            .clamp(left, width);
        let bottom = ((bounds.origin.y.0 + bounds.size.height.0) / shrink)
            .ceil()
            .clamp(top, height);

        [
            left as u32,
            top as u32,
            (right - left) as u32,
            (bottom - top) as u32,
        ]
    }

    /// Draws a filtered layer back into its parent, clipped to the layer's bounds.
    fn composite_layer(
        &self,
        source: &wgpu::TextureView,
        bounds: Bounds<ScaledPixels>,
        composite: Composite,
        instances: &InstanceBinding,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let width = self.frame_size.0 as f32;
        let height = self.frame_size.1 as f32;
        let left = bounds.origin.x.0.max(0.).min(width);
        let top = bounds.origin.y.0.max(0.).min(height);
        let right = (bounds.origin.x.0 + bounds.size.width.0).max(0.).min(width);
        let bottom = (bounds.origin.y.0 + bounds.size.height.0)
            .max(0.)
            .min(height);
        if right <= left || bottom <= top {
            return;
        }

        // Within what the pass is scissored to, which is all of it unless only damage is drawn.
        let [pass_left, pass_top, pass_width, pass_height] = self.pass_scissor.get();
        let (own_left, own_top) = (left as u32, top as u32);
        let own_right = own_left + (right - left) as u32;
        let own_bottom = own_top + (bottom - top) as u32;
        let left = own_left.max(pass_left);
        let top = own_top.max(pass_top);
        let right = own_right.min(pass_left + pass_width);
        let bottom = own_bottom.min(pass_top + pass_height);
        if right <= left || bottom <= top {
            return;
        }

        let texture = self.filter_bind_group(source);
        let resources = self.resources();
        pass.set_pipeline(match composite {
            Composite::Copy => &resources.pipelines.composite,
            Composite::Moved => &resources.pipelines.moved,
            Composite::Masked => &resources.pipelines.masked,
            Composite::Blurred => &resources.pipelines.blurred,
        });
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        pass.set_scissor_rect(left, top, right - left, bottom - top);
        pass.draw(0..4, instances.first_instance..instances.first_instance + 1);
        pass.set_scissor_rect(pass_left, pass_top, pass_width, pass_height);
    }

    /// Flattens open layers in source coordinates so nested backdrops can sample their ancestors.
    /// The original targets stay unchanged for their eventual filtered composites.
    fn backdrop_source(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
        depth: usize,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<wgpu::TextureView> {
        if depth == 0 {
            return Ok(frame.clone());
        }
        let target = self.filter_view(FilterTarget::Backdrop);
        let bounds = [0., 0., self.frame_size.0 as f32, self.frame_size.1 as f32];
        let params = self.write_instance_binding(
            "backdrop_source_params",
            instance_offset,
            &[MaskParams {
                source_bounds: bounds,
                fade_bounds: bounds,
                scale: 1.,
                opacity: 1.,
                ..Default::default()
            }],
        )?;
        let mut sources = vec![frame.clone()];
        sources.extend((0..depth).map(|level| self.filter_view(FilterTarget::Layer(level))));
        let clip = clip.unwrap_or_else(|| {
            Bounds::new(
                point(ScaledPixels(0.), ScaledPixels(0.)),
                size(ScaledPixels(bounds[2]), ScaledPixels(bounds[3])),
            )
        });
        let mut pass = self.resume_pass(
            encoder,
            "backdrop_source",
            &target,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            None,
        );
        for source in &sources {
            self.composite_layer(source, clip, Composite::Copy, &params, &mut pass);
        }
        drop(pass);
        Ok(target)
    }

    /// Blurs a source and returns the target holding the result, at full size. A `spare` source
    /// is a layer nothing reads again, so the blur writes its result back into it rather than
    /// into a full-size target of its own.
    fn blur_source(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        spare: bool,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<wgpu::TextureView> {
        match BlurPasses::for_sigma(sigma) {
            BlurPasses::Gaussian(sigma) => {
                self.gaussian_blur(encoder, source, spare, sigma, clip, instance_offset)
            }
            BlurPasses::Pyramid(pyramid) => self.pyramid_blur(
                encoder,
                source,
                spare.then_some((source, [0., 0.])),
                pyramid,
                clip,
                instance_offset,
            ),
        }
    }

    /// Blurs a source across into the scratch target and down into level zero, or back into a
    /// `spare` source, both at full size. The pass across covers the clip grown by the kernel,
    /// since the pass down reads that far above and below it.
    fn gaussian_blur(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        spare: bool,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<wgpu::TextureView> {
        let scratch = self.gaussian_across(encoder, source, sigma, clip, None, instance_offset)?;
        let down = self.write_instance_binding(
            "gaussian_down_bind_group",
            instance_offset,
            &[BlurParams {
                direction: [0., 1.],
                radius: sigma,
                level: 0,
            }],
        )?;
        let settled = match spare {
            true => source.clone(),
            false => self.filter_view(FilterTarget::Level(0)),
        };
        let gaussian = self.resources().pipelines.gaussian.clone();
        let within = clip.map(|clip| self.scissor(clip.dilate(ScaledPixels(1.)), 1));
        self.fullscreen_pass(
            encoder,
            "gaussian_down",
            &gaussian,
            &scratch,
            &settled,
            &down,
            within,
        );
        Ok(settled)
    }

    /// Blurs a source across into the scratch target, or `into` when it is given, and returns
    /// it. The pass covers the clip grown by the kernel, since the pass down reads that far above
    /// and below it.
    fn gaussian_across(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        into: Option<wgpu::TextureView>,
        instance_offset: &mut u64,
    ) -> Result<wgpu::TextureView> {
        let across = self.write_instance_binding(
            "gaussian_across_bind_group",
            instance_offset,
            &[BlurParams {
                direction: [1., 0.],
                radius: sigma,
                level: 0,
            }],
        )?;
        let scratch = into.unwrap_or_else(|| self.filter_view(FilterTarget::Scratch));
        let gaussian = self.resources().pipelines.gaussian.clone();
        let reach = (sigma * GAUSSIAN_REACH).ceil() + 1.;
        let within = clip.map(|clip| self.scissor(clip.dilate(ScaledPixels(reach)), 1));
        self.fullscreen_pass(
            encoder,
            "gaussian_across",
            &gaussian,
            source,
            &scratch,
            &across,
            within,
        );
        Ok(scratch)
    }

    /// Blurs at successively smaller levels and upsamples to the original size.
    fn pyramid_blur(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        destination: Option<(&wgpu::TextureView, [f32; 2])>,
        pyramid: Pyramid,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<wgpu::TextureView> {
        let deepest = pyramid.levels;
        // A pass reads a level of its own, so each gets its own parameters, which name it.
        let mut params = |label: &str, level: usize, direction: [f32; 2], radius: f32| {
            self.write_instance_binding(
                label,
                instance_offset,
                &[BlurParams {
                    direction,
                    radius,
                    level: level as u32,
                }],
            )
        };
        // Only the last upsample writes a cropped image. All earlier levels stay
        // on the frame grid, including the pixels outside the clip the kernel reads.
        let origin = destination.map_or([0., 0.], |(_, origin)| origin);
        let reads = (0..=deepest)
            .map(|level| {
                let offset = if level == 1 { origin } else { [0., 0.] };
                params("pyramid_bind_group", level, offset, 0.)
            })
            .collect::<Result<Vec<_>>>()?;
        let across = params("pyramid_across", deepest, [1., 0.], pyramid.sigma)?;
        let along = params("pyramid_along", deepest, [0., 1.], pyramid.sigma)?;
        let levels: Vec<wgpu::TextureView> = (0..=deepest)
            .map(|level| match (level, destination) {
                (0, Some((destination, _))) => destination.clone(),
                _ => self.filter_view(FilterTarget::Level(level)),
            })
            .collect();
        let spread = self.filter_view(FilterTarget::Spread(deepest));
        let resources = self.resources();
        let down = resources.pipelines.pyramid_down.clone();
        let up = resources.pipelines.pyramid_up.clone();
        let gaussian = resources.pipelines.gaussian.clone();

        // The targets are never cleared, so a pass reads stale texels past what the one before
        // it wrote. Each pass writes the clip grown by everything the passes after it read, which
        // keeps those stale texels out of the clip.
        let within = |level: usize, margin: f32| {
            clip.map(|clip| self.scissor(clip.dilate(ScaledPixels(margin)), 1 << level))
        };

        for level in 1..=deepest {
            let from = match level {
                1 => source,
                _ => &levels[level - 1],
            };
            self.fullscreen_pass(
                encoder,
                "pyramid_down",
                &down,
                from,
                &levels[level],
                &reads[level - 1],
                within(level, pyramid.down_margin(level)),
            );
        }
        self.fullscreen_pass(
            encoder,
            "pyramid_across",
            &gaussian,
            &levels[deepest],
            &spread,
            &across,
            within(deepest, pyramid.across_margin()),
        );
        self.fullscreen_pass(
            encoder,
            "pyramid_along",
            &gaussian,
            &spread,
            &levels[deepest],
            &along,
            within(deepest, pyramid.along_margin()),
        );
        for level in (0..deepest).rev() {
            self.fullscreen_pass(
                encoder,
                "pyramid_up",
                &up,
                &levels[level + 1],
                &levels[level],
                &reads[level + 1],
                within(level, pyramid.up_margin(level)).map(|[x, y, w, h]| match level {
                    0 => [x - origin[0] as u32, y - origin[1] as u32, w, h],
                    _ => [x, y, w, h],
                }),
            );
        }
        Ok(levels[0].clone())
    }

    /// Draws one full-screen pass from `source` into `target`, within `within` when it is given.
    /// The target is loaded rather than cleared, since the pass writes every texel it covers.
    fn fullscreen_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::RenderPipeline,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
        instances: &InstanceBinding,
        within: Option<[u32; 4]>,
    ) {
        let texture = self.filter_bind_group(source);
        gpui::frame_stats::count_pass();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });

        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        if let Some([left, top, width, height]) = within {
            pass.set_scissor_rect(left, top, width, height);
        }
        pass.draw(0..4, instances.first_instance..instances.first_instance + 1);
    }

    fn draw_backdrops(
        &self,
        binding: &InstanceBinding,
        blurred: &wgpu::TextureView,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let texture = self.filter_bind_group(blurred);
        let instances = binding.first_instance + range.start..binding.first_instance + range.end;
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &binding.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        // The hole first, the blurred copy into it second: together they are
        // `dst = mix(dst, blurred, k)`, which leaves a see-through window as clear as it was.
        pass.set_pipeline(&self.resources().pipelines.backdrop_punch);
        pass.draw(0..4, instances.clone());
        pass.set_pipeline(&self.resources().pipelines.backdrops);
        pass.draw(0..4, instances);
    }

    /// Draws every layer the frame can draw ahead of itself into a target of its own and returns,
    /// by layer, what is left to composite. The frame pass then composites each where its first
    /// batch was, without breaking off to draw the layer and resuming afterwards, which costs a
    /// tiled GPU the whole frame loaded back into its tiles every time.
    #[allow(clippy::too_many_arguments)]
    fn prerender_layers(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &PrerenderedLayer<'_>,
        roots: &[bool],
        composited: &mut [bool],
        instance_offset: &mut u64,
    ) -> Result<Vec<Option<Prerendered>>> {
        let mut prerendered: Vec<Option<Prerendered>> =
            (0..frame.scene.effects.len()).map(|_| None).collect();
        let mut slots = 0;
        // A root the damage does not reach is left undrawn, and its batches draw nothing.
        let roots = (0..roots.len()).filter(|root| roots[*root] && !frame.plan.skip[*root]);
        for root in roots {
            let result = self.prerender_layer(
                encoder,
                frame,
                root,
                0,
                &mut slots,
                composited,
                instance_offset,
            )?;
            prerendered[root] = Some(result);
        }
        // Targets past the ones this frame drew go once they idle as long as the shared ones do:
        // making one again costs the first frame of the next screen with as many layers.
        let now = self.frame_time;
        let bind_groups = &self.resources.filter_bind_groups;
        let mut slot = 0;
        self.prerender_targets.retain(|target| {
            slot += 1;
            let keep = slot <= slots || now.duration_since(target.used) < IDLE_RELEASE;
            if !keep {
                bind_groups.borrow_mut().remove(&target.view);
                target.texture.destroy();
            }
            keep
        });
        Ok(prerendered)
    }

    /// Draws the layer at `index`, `depth` layers deep, ahead of the frame: the layers inside it
    /// first, each into a target of its own, then its own batches with theirs composited in
    /// place. Returns what is left to composite it.
    #[allow(clippy::too_many_arguments)]
    fn prerender_layer(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &PrerenderedLayer<'_>,
        index: usize,
        depth: usize,
        slots: &mut usize,
        composited: &mut [bool],
        instance_offset: &mut u64,
    ) -> Result<Prerendered> {
        let scene = frame.scene;
        let plan = frame.plan;
        let slot = *slots;
        if !matches!(frame.kept[index], Kept::Fill(_)) {
            *slots += 1;
        }
        let children_start = *slots;
        let mut inside = FxHashMap::default();
        for child in
            (0..scene.effects.len()).filter(|child| scene.effects[*child].parent == Some(index))
        {
            if !matches!(frame.kept[child], Kept::Hit(_)) && !plan.skip[child] {
                let result = self.prerender_layer(
                    encoder,
                    frame,
                    child,
                    depth + 1,
                    slots,
                    composited,
                    instance_offset,
                )?;
                inside.insert(child, result);
            }
        }

        // A cached blur reads this source once and writes to its own cache texture.
        // Every such layer can share a source because its children have finished and
        // the main pass has not opened any of its own layers yet.
        let view = match frame.kept[index] {
            Kept::Fill(_) if scene.effects[index].filter.blurs() => {
                self.filter_view(FilterTarget::Layer(0))
            }
            Kept::Fill(key) => self.claim_blurred_layer(key, self.frame_size, [0., 0.]),
            _ => self.prerender_target(slot),
        };
        // The parent consumes all of its children's scratch textures in this pass.
        // Only its own result has to survive for the next composite.
        *slots = children_start;
        let need = plan.need[index];
        {
            let mut pass = self.resume_pass(
                encoder,
                "prerender_pass",
                &view,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                need,
            );
            for (batch, drawn) in frame
                .batches
                .iter()
                .enumerate()
                .filter(|(_, drawn)| drawn.chain.get(depth) == Some(&index))
            {
                // A layer inside is composited where its first batch was, in place of them all.
                if let Some(child) = drawn.chain.get(depth + 1).copied() {
                    if std::mem::replace(&mut composited[child], true) {
                        continue;
                    }
                    match (frame.kept[child], inside.get(&child)) {
                        (Kept::Hit(at), _) => {
                            self.composite_kept(scene, child, at, instance_offset, &mut pass)?
                        }
                        (_, Some(result)) => self.composite_layer(
                            &result.view,
                            result.scissor,
                            result.composite,
                            &result.params,
                            &mut pass,
                        ),
                        (_, None) => {}
                    }
                    continue;
                }
                if !plan.draws(batch, need) {
                    continue;
                }
                self.draw_plain_batch(
                    &drawn.batch,
                    drawn.tiles.clone(),
                    frame.instance_bindings,
                    true,
                    &mut pass,
                )?;
            }
        }
        let layer = scene.effects[index];
        let clip = layer.destination_clip();
        // Drawn into a target of its own, the layer composites into nothing `close_layer`
        // would look up by depth.
        let (_, view, params, composite) = self.close_layer(
            encoder,
            layer,
            clip,
            0,
            &view,
            instance_offset,
            frame.kept[index].fill(),
            Some(view.clone()),
            plan.need_of(layer.parent),
        )?;
        Ok(Prerendered {
            view,
            scissor: layer.destination_scissor_bounds(clip),
            composite,
            params,
        })
    }

    /// The target the layer drawn `slot`th ahead of the frame is drawn into.
    fn prerender_target(&mut self, slot: usize) -> wgpu::TextureView {
        while self.prerender_targets.len() <= slot {
            let target = Scratch::new(
                &self.resources().device,
                "prerendered_layer",
                self.target_format,
                self.frame_size,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                self.frame_time,
            );
            self.prerender_targets.push(target);
        }
        self.prerender_targets[slot].touch(self.frame_time)
    }

    /// Composites the kept layer at `index`, from `blurred_layers[at]`, into the pass in hand.
    fn composite_kept(
        &mut self,
        scene: &Scene,
        index: usize,
        at: usize,
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let layer = scene.effects[index];
        let clip = layer.destination_clip();
        let mut mask = mask_params(layer, clip);
        // A narrow blur was kept blurred across only, and is blurred down on its way back.
        let composite = match BlurPasses::for_sigma(layer.filter.blur) {
            _ if !layer.filter.blurs() => Composite::of(layer),
            BlurPasses::Gaussian(sigma) => {
                mask.pad = sigma;
                Composite::Blurred
            }
            BlurPasses::Pyramid(_) => Composite::of(layer),
        };
        mask.texture_origin = self.blurred_layers[at].origin;
        let params =
            self.write_instance_binding("kept_layer_bind_group", instance_offset, &[mask])?;
        let reduced = self.blurred_layers[at].image.view.clone();
        self.composite_layer(
            &reduced,
            layer.destination_scissor_bounds(clip),
            composite,
            &params,
            pass,
        );
        Ok(())
    }

    /// Draws a batch of primitives, anything but backdrops, into the pass in hand. `in_layer` is
    /// whether the pass fills an offscreen layer rather than the frame.
    fn draw_plain_batch(
        &mut self,
        batch: &PrimitiveBatch,
        tiles: Range<usize>,
        instance_bindings: &InstanceBindings,
        in_layer: bool,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        match batch {
            PrimitiveBatch::Quads(range) => self.draw_instances(
                &instance_bindings.quads,
                &self.resources().pipelines.quads,
                instance_range(range.clone()),
                pass,
            ),
            PrimitiveBatch::Shaders { shader, range } => {
                if let Some(pipeline) = self.custom_pipeline(*shader) {
                    // A custom shader reads globals of its own, so the renderer's go back once it
                    // has drawn.
                    let resources = self.resources();
                    pass.set_bind_group(0, &resources.shader_globals_bind_group, &[]);
                    self.draw_instances(
                        &instance_bindings.shaders,
                        &pipeline,
                        instance_range(range.clone()),
                        pass,
                    );
                    pass.set_bind_group(0, &resources.globals_bind_group, &[]);
                }
            }
            PrimitiveBatch::Shadows(range) => self.draw_instances(
                &instance_bindings.shadows,
                &self.resources().pipelines.shadows,
                instance_range(range.clone()),
                pass,
            ),
            PrimitiveBatch::Paths(_) => self.draw_instances(
                &instance_bindings.path_tiles.tiles,
                &self.resources().pipelines.path_tiles,
                instance_range(tiles),
                pass,
            ),
            PrimitiveBatch::Underlines(range) => self.draw_instances(
                &instance_bindings.underlines,
                &self.resources().pipelines.underlines,
                instance_range(range.clone()),
                pass,
            ),
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                self.draw_sprites(
                    &instance_bindings.monochrome_sprites,
                    *texture_id,
                    &self.resources().pipelines.mono_sprites,
                    instance_range(range.clone()),
                    pass,
                )?;
            }
            PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                let resources = self.resources();
                // See `fs_subpixel_sprite_layered` for why a layer needs a different blend than
                // the frame.
                let pipeline = match in_layer {
                    false => resources.pipelines.subpixel_sprites.as_ref(),
                    true => resources.pipelines.subpixel_sprites_layered.as_ref(),
                };
                self.draw_sprites(
                    &instance_bindings.subpixel_sprites,
                    *texture_id,
                    pipeline.unwrap_or(&resources.pipelines.mono_sprites),
                    instance_range(range.clone()),
                    pass,
                )?;
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                self.draw_sprites(
                    &instance_bindings.polychrome_sprites,
                    *texture_id,
                    &self.resources().pipelines.poly_sprites,
                    instance_range(range.clone()),
                    pass,
                )?;
            }
            // Backdrops break the pass and are drawn by the frame loop. Surfaces are macOS-only
            // for video playback and native views are only composited by the Metal renderer.
            PrimitiveBatch::Backdrops(_)
            | PrimitiveBatch::Surfaces(_)
            | PrimitiveBatch::NativeViews(_) => {}
        }
        Ok(())
    }

    /// Keep just the texels written by the last upsample. Transformed
    /// layers keep the frame grid for bilinear sampling.
    fn cached_region(
        &self,
        bounds: Bounds<ScaledPixels>,
        pyramid: Pyramid,
    ) -> ((u32, u32), [f32; 2]) {
        let [x, y, width, height] =
            self.scissor(bounds.dilate(ScaledPixels(pyramid.up_margin(0))), 1);
        if width == 0 || height == 0 {
            return (self.frame_size, [0., 0.]);
        }
        ((width, height), [x as f32, y as f32])
    }

    /// What the cache makes of each filtered layer this frame. A kept layer this frame draws
    /// again is marked used first, before anything is claimed, so no claim can take it. Only as
    /// many layers are filled as there is room left for: one past that would cost a texture made
    /// and destroyed again every frame.
    fn keep_layers(&mut self, scene: &Scene) -> Vec<Kept> {
        let frame = self.frame_count;
        let keys: Vec<Option<u64>> = (0..scene.effects.len())
            .map(|index| layer_key(scene, index, self.frame_size))
            .collect();
        let mut kept: Vec<Kept> = keys
            .iter()
            .map(|key| {
                let Some(key) = key else {
                    return Kept::Live;
                };
                match self
                    .blurred_layers
                    .iter_mut()
                    .position(|kept| kept.key == *key)
                {
                    Some(at) => {
                        self.blurred_layers[at].frame = frame;
                        self.blurred_layers[at].used = self.frame_time;
                        Kept::Hit(at)
                    }
                    None => Kept::Spill,
                }
            })
            .collect();
        let hits = kept
            .iter()
            .filter(|kept| matches!(kept, Kept::Hit(_)))
            .count();
        let mut room = BLURRED_LAYERS_KEPT.saturating_sub(hits);
        for (kept, key) in kept.iter_mut().zip(&keys) {
            if let (Kept::Spill, Some(key)) = (*kept, key)
                && room > 0
            {
                room -= 1;
                *kept = Kept::Fill(*key);
            }
        }
        kept
    }

    /// Reuse the smallest idle texture that fits. The frame can still refer to
    /// any cache entry by index, so only append new entries until submission.
    fn claim_blurred_layer(
        &mut self,
        key: u64,
        size: (u32, u32),
        origin: [f32; 2],
    ) -> wgpu::TextureView {
        let frame = self.frame_count;
        let free = self
            .blurred_layers
            .iter_mut()
            .filter(|layer| layer.frame != frame)
            .filter(|layer| {
                layer.image.texture.width() >= size.0 && layer.image.texture.height() >= size.1
            })
            .min_by_key(|layer| {
                u64::from(layer.image.texture.width()) * u64::from(layer.image.texture.height())
            });
        if let Some(kept) = free {
            kept.key = key;
            kept.frame = frame;
            kept.used = self.frame_time;
            kept.origin = origin;
            return kept.image.view.clone();
        }
        let image = Scratch::new(
            &self.resources().device,
            "blurred_layer",
            self.target_format,
            size,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            self.frame_time,
        );
        let view = image.view.clone();
        self.blurred_layers.push(BlurredLayer {
            key,
            image,
            origin,
            frame,
            used: self.frame_time,
        });
        view
    }

    /// Lets go of every target a layer is drawn ahead into or kept in, drawn through a moment
    /// ago or not.
    fn release_targets(&mut self) {
        let bind_groups = &self.resources.filter_bind_groups;
        for target in self.prerender_targets.drain(..) {
            bind_groups.borrow_mut().remove(&target.view);
            target.texture.destroy();
        }
        for kept in self.blurred_layers.drain(..) {
            bind_groups.borrow_mut().remove(&kept.image.view);
            kept.image.texture.destroy();
        }
        self.resources.release_targets();
    }

    /// Lets go of kept layers that have idled as long as offscreen targets may, and of the
    /// longest idle past `BLURRED_LAYERS_KEPT`. One the frame did not draw stays a while, so a
    /// sheet or menu that comes back the way it left is composited from its first frame.
    fn drop_unused_blurred_layers(&mut self) {
        let now = self.frame_time;
        self.blurred_layers
            .sort_by_key(|kept| std::cmp::Reverse(kept.used));
        let bind_groups = &self.resources.filter_bind_groups;
        let mut count = 0;
        self.blurred_layers.retain(|kept| {
            count += 1;
            let keep = count <= BLURRED_LAYERS_KEPT && now.duration_since(kept.used) < IDLE_RELEASE;
            if !keep {
                bind_groups.borrow_mut().remove(&kept.image.view);
                kept.image.texture.destroy();
            }
            keep
        });
    }

    /// The texture the frame is drawn into when it is drawn offscreen, once one exists.
    fn frame_texture(&self) -> Option<wgpu::Texture> {
        let frame = self.resources().filter_targets.frame.as_ref();
        frame.map(|scratch| scratch.texture.clone())
    }

    /// The view of one filter target, created at the surface's size (shrunk for a blur level) if
    /// no frame has drawn through it since it was last released.
    fn filter_view(&mut self, target: FilterTarget) -> wgpu::TextureView {
        let format = self.target_format;
        let size = shrunk(
            (self.frame_size.0.max(1), self.frame_size.1.max(1)),
            target.shrink(),
        );
        let now = self.frame_time;
        let resources = self.resources_mut();
        let device = &resources.device;
        resources
            .filter_targets
            .slot(target)
            .get_or_insert_with(|| {
                Scratch::new(
                    device,
                    &target.label(),
                    format,
                    size,
                    1,
                    // the frame is copied into the window when it can be
                    match target {
                        FilterTarget::Frame => {
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_SRC
                        }
                        _ => {
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING
                        }
                    },
                    now,
                )
            })
            .touch(now)
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);
        self.discard_held_frame();

        let Some(core) = self.core_mut() else {
            return;
        };
        let resources = &mut core.resources;

        // Wait for any in-flight GPU work to complete before destroying textures
        if let Err(e) = resources.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            warn!("Failed to poll device during resize: {e:?}");
        }

        // Destroy the old targets before configuring the surface to avoid GPU memory spikes.
        // The next frame that needs them recreates them at the new size.
        resources.invalidate_intermediate_textures();

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.is_bgr = is_bgr;
            core.damage.invalidate();
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = self.surface_config.format;
        self.discard_held_frame();

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Renders the scene and presents it at once. Returns false when no frame reached the
    /// surface, in which case the caller should try again later.
    pub fn draw(&mut self, scene: &Scene) -> bool {
        self.held_frame = None;
        let Some(frame) = self.render(scene) else {
            return false;
        };
        self.present(frame);
        true
    }

    /// Renders the scene and submits its GPU work but keeps the frame back until
    /// [`Self::present_held`]. Drawing ahead like this gives a frame the whole interval up to
    /// its present, rather than whatever the compositor leaves after it asks for one.
    pub fn draw_held(&mut self, scene: &Scene) -> bool {
        self.held_frame = None;
        let Some(frame) = self.render(scene) else {
            return false;
        };
        self.held_frame = Some(frame);
        true
    }

    /// Whether a frame from [`Self::draw_held`] is waiting to be presented.
    pub fn has_held_frame(&self) -> bool {
        self.held_frame.is_some()
    }

    /// Presents the frame that [`Self::draw_held`] kept back. Returns false when there was none.
    pub fn present_held(&mut self) -> bool {
        let Some(frame) = self.held_frame.take() else {
            return false;
        };
        self.present(frame);
        true
    }

    /// Drops a held frame unpresented, because the surface is about to change under it. The
    /// next [`Self::needs_redraw`] then asks for a new one.
    fn discard_held_frame(&mut self) {
        if self.held_frame.take().is_some() {
            self.needs_redraw = true;
        }
    }

    fn present(&mut self, frame: wgpu::SurfaceTexture) {
        let RendererState::Ready { core, .. } = &self.state else {
            return;
        };
        let present_start = gpui::frame_stats::start();
        core.resources.queue.present(frame);
        gpui::frame_stats::record(gpui::frame_stats::Phase::QueuePresent, present_start);
        gpui::frame_stats::mark_presented();
    }

    /// Acquires a surface texture, renders the scene into it and submits the work. Returns
    /// None when the surface could not give a texture or the frame failed.
    fn render(&mut self, scene: &Scene) -> Option<wgpu::SurfaceTexture> {
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return None;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return None;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return None;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let acquire_start = gpui::frame_stats::start();
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return None;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return None;
            }
        };

        gpui::frame_stats::record(gpui::frame_stats::Phase::Acquire, acquire_start);
        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let encode_start = gpui::frame_stats::start();
        let copyable = self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::COPY_DST)
            .then_some(&frame.texture);
        if let Err(error) =
            core.render_frame(scene, &frame_view, copyable, size, wgpu::Color::TRANSPARENT)
        {
            log::error!("{error:#}");
            return None;
        }

        gpui::frame_stats::record(gpui::frame_stats::Phase::Encode, encode_start);
        Some(frame)
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Arc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let uses_texture_instance_data = context.uses_texture_instance_data();
        let dual_source_blending = context.supports_dual_source_blending();
        let bind_group_layouts =
            Self::create_bind_group_layouts(&device, uses_texture_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            &bind_group_layouts,
            target_format,
            alpha_mode,
            dual_source_blending,
            uses_texture_instance_data,
        );
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let shader_globals_size = std::mem::size_of::<ShaderGlobals>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let shader_globals_offset = globals_size.next_multiple_of(uniform_alignment);
        let gamma_offset =
            (shader_globals_offset + shader_globals_size).next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_SIZE.min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_SIZE.min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                wgpu::COPY_BUFFER_ALIGNMENT,
            )
        };
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let shader_globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shader_globals_bind_group"),
            layout: &bind_group_layouts.shader_globals,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &globals_buffer,
                    offset: shader_globals_offset,
                    size: NonZeroU64::new(shader_globals_size),
                }),
            }],
        });
        let instance_bind_groups =
            Self::create_instance_bind_groups(&device, &bind_group_layouts, &instance_data);
        let max_texture_size = device.limits().max_texture_dimension_2d;

        Self {
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals_buffer,
                globals_bind_group,
                shader_globals_bind_group,
                instance_bind_groups,
                instance_data,
                // Offscreen targets are created by the first frame that draws through them,
                // once the target is known to be healthy, and released again when they go unused.
                filter_targets: FilterTargets::default(),
                filter_bind_groups: RefCell::default(),
            },
            atlas,
            shader_globals_offset,
            gamma_offset,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            instance_upload: Vec::new(),
            instance_upload_start: 0,
            uploaded: Vec::new(),
            uploaded_start: 0,
            gpu_timer: None,
            prerender_targets: Vec::new(),
            shaders_seen: 0,
            precompiling: FxHashMap::default(),
            blurred_layers: Vec::new(),
            frame_count: 0,
            instance_data_peak: 0,
            instance_data_window: Instant::now(),
            uses_texture_instance_data,
            frame_time: Instant::now(),
            frame_size: (0, 0),
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            adapter_info: context.adapter.get_info(),
            depth_texture: None,
            target_format,
            max_texture_size,
            tracks_damage: false,
            damage: damage::Tracker::default(),
            cleared: None,
            checks_damage: false,
            checking: false,
            checked: (0, 0),
            pass_scissor: Cell::new([0; 4]),
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        self.resources.pipelines = Self::create_pipelines(
            &self.resources.device,
            &self.resources.bind_group_layouts,
            surface_format,
            alpha_mode,
            self.dual_source_blending,
            self.uses_texture_instance_data,
        );
        // Custom shaders compiled for the old target compile again for the new one.
        self.precompiling.clear();
        self.shaders_seen = 0;
        self.damage.invalidate();
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    /// Draws `scene` into `target_view`. A `target_texture`, the texture behind that view when
    /// it can be copied into, takes a frame drawn offscreen by copy rather than by a pass.
    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        target_texture: Option<&wgpu::Texture>,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
    ) -> Result<wgpu::SubmissionIndex> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        // A backdrop near the right or bottom edge reads what the scene drew past it, so the
        // frame is drawn that much larger and only the window's part of it is shown. A frame
        // drawn straight into the window has nowhere to put it.
        let overscan = match self.uses_texture_instance_data {
            true => (0, 0),
            false => (
                (scene.overscan.width.0.max(0) as u32)
                    .min(self.max_texture_size - size.width.0 as u32),
                (scene.overscan.height.0.max(0) as u32)
                    .min(self.max_texture_size - size.height.0 as u32),
            ),
        };
        let frame_size = (
            size.width.0 as u32 + overscan.0,
            size.height.0 as u32 + overscan.1,
        );
        if frame_size != self.frame_size {
            self.resources.invalidate_intermediate_textures();
            self.blurred_layers.clear();
            self.prerender_targets.clear();
            self.frame_size = frame_size;
        }
        self.frame_time = Instant::now();

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        let shader_globals = ShaderGlobals {
            viewport_size: [frame_size.0 as f32, frame_size.1 as f32],
            premultiplied_alpha: self.resources.pipelines.premultiplied_alpha as u32,
            pad: 0,
        };
        self.resources.queue.write_buffer(
            &self.resources.globals_buffer,
            self.shader_globals_offset,
            bytemuck::bytes_of(&shader_globals),
        );
        self.resources.queue.write_buffer(
            &self.resources.globals_buffer,
            self.gamma_offset,
            bytemuck::bytes_of(&gamma_params),
        );

        let overscanned = overscan != (0, 0);
        let submission = self
            .record_frame(scene, target_view, target_texture, clear_color, overscanned)
            .inspect_err(|_| {
                // Queue writes are staged before encoding; flush them even if the frame fails.
                self.resources.queue.submit(std::iter::empty());
                // The kept copy of the frame may hold part of this one.
                self.damage.invalidate();
            })?;
        if self.checks_damage
            && matches!(
                self.damage.last(),
                Some(Damage::Partial(_) | Damage::Unchanged)
            )
            && let Err(error) = self.check_damage(scene, clear_color, overscanned)
        {
            log::error!("damage: cannot check the frame: {error:#}");
        }
        Ok(submission)
    }

    /// Draws the frame just drawn over the kept copy of the last one again whole, into a texture
    /// of its own, and logs every pixel where the two differ. `GPUI_DAMAGE_VERIFY=1` turns it on
    /// to check damage tracking in a running app. It waits on the GPU twice a frame.
    fn check_damage(
        &mut self,
        scene: &Scene,
        clear_color: wgpu::Color,
        overscanned: bool,
    ) -> Result<()> {
        let (width, height) = self.frame_size;
        let texture = self
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("damage_check"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.checking = true;
        let drawn = self.record_frame(scene, &view, None, clear_color, overscanned);
        self.checking = false;
        drawn?;
        let kept = self.frame_texture().context("the kept frame is gone")?;
        let whole = self.read_texture(&texture)?;
        let partial = self.read_texture(&kept)?;
        texture.destroy();

        let (mut count, mut differs) = (0usize, Rect::EMPTY);
        for (index, (a, b)) in whole.chunks(4).zip(partial.chunks(4)).enumerate() {
            if a != b {
                count += 1;
                let (x, y) = ((index as u32 % width) as i32, (index as u32 / width) as i32);
                differs = differs.union(Rect {
                    left: x,
                    top: y,
                    right: x + 1,
                    bottom: y + 1,
                });
            }
        }
        self.checked.0 += 1;
        if count > 0 {
            self.checked.1 += 1;
            log::error!(
                "damage: {count} pixels within {differs:?} differ from a whole frame, damage {:?}",
                self.damage.last()
            );
        }
        if self.checked.0.is_multiple_of(300) {
            log::info!(
                "damage: {} frames checked against whole frames, {} differed",
                self.checked.0,
                self.checked.1
            );
        }
        Ok(())
    }

    /// Reads a texture of the frame's format back, row after row with no padding. It waits for
    /// the GPU.
    fn read_texture(&self, texture: &wgpu::Texture) -> Result<Vec<u8>> {
        let resources = self.resources();
        let (width, height) = (texture.width(), texture.height());
        let row = width * 4;
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = resources.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("damage_check_readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("damage_check_encoder"),
                });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        let submission = resources.queue.submit(std::iter::once(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("cannot wait for the readback")?;
        receiver.recv().context("the readback was dropped")??;
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .context("cannot read the readback")?;
        let mut bytes = Vec::with_capacity((row * height) as usize);
        for line in mapped.chunks(padded as usize) {
            bytes.extend_from_slice(&line[..row as usize]);
        }
        drop(mapped);
        buffer.unmap();
        Ok(bytes)
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        frame_texture: Option<&wgpu::Texture>,
        clear_color: wgpu::Color,
        overscanned: bool,
    ) -> Result<wgpu::SubmissionIndex> {
        self.precompile_custom_shaders();
        let mut instance_offset = 0;
        // A frame that failed partway leaves records nothing will draw.
        self.instance_upload.clear();
        let filtered = !(scene.backdrops.is_empty() && scene.effects.is_empty())
            && !self.uses_texture_instance_data;
        let instance_bindings = self
            .write_instances(scene, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                )
            })?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        let globals = GlobalParams {
            viewport_size: [self.frame_size.0 as f32, self.frame_size.1 as f32],
            path_paint_base: instance_bindings.path_tiles.paint_base,
            path_curve_base: instance_bindings.path_tiles.curve_base,
            depth_scale,
            quad_count: scene.quads.len() as u32,
            premultiplied_alpha: self.resources().pipelines.premultiplied_alpha as u32,
            pad: 0,
        };
        self.resources().queue.write_buffer(
            &self.resources().globals_buffer,
            0,
            bytemuck::bytes_of(&globals),
        );
        self.atlas.flush_masks();
        self.prepare_texture_bind_groups(scene);
        // Without the depth pre-pass the frame takes no depth attachment, as no fork pass does.
        let depth_view = match DEPTH_PREPASS {
            true => {
                let (width, height) = self.frame_size;
                self.ensure_depth_texture(size(
                    DevicePixels(width as i32),
                    DevicePixels(height as i32),
                ));
                let depth_texture = self.depth_texture.as_ref();
                Some(depth_texture.context("depth texture missing")?.view.clone())
            }
            false => None,
        };
        // Quad depths rely on a quad's instance index being its index in `scene.quads`.
        debug_assert!(!DEPTH_PREPASS || instance_bindings.quads.first_instance == 0);

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });
        let timestamps =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if self.gpu_timer.is_none()
            && gpui::frame_stats::enabled()
            && self.resources().device.features().contains(timestamps)
        {
            let resources = self.resources();
            self.gpu_timer = Some(GpuTimer::new(&resources.device, &resources.queue));
        }
        let timed = self
            .gpu_timer
            .as_mut()
            .and_then(|timer| timer.begin(&mut encoder));

        // Layers composite into whatever they are drawn over, so only a backdrop — which samples
        // the frame itself — is worth routing the whole frame through a texture for, and an
        // overscan, which the window has no room for. A frame that draws only its damage is drawn
        // over a kept copy of the last one, which goes the same way.
        let backdropped = (filtered && !scene.backdrops.is_empty()) || overscanned;

        self.frame_count += 1;
        let kept: Vec<Kept> = match filtered {
            true => self.keep_layers(scene),
            false => Vec::new(),
        };
        let mut composited = vec![false; kept.len()];
        let batches = frame_batches(scene, filtered);
        let roots: Vec<bool> = (0..kept.len())
            .map(|index| prerenderable(scene, &kept, index))
            .collect();
        let hit: Vec<bool> = kept
            .iter()
            .map(|kept| matches!(kept, Kept::Hit(_)))
            .collect();
        let unmergeable: Vec<bool> = kept
            .iter()
            .map(|kept| !matches!(kept, Kept::Live))
            .collect();
        let groups = damage::groups(
            scene,
            batches.iter().map(|drawn| drawn.chain.as_slice()),
            &hit,
            &roots,
            &unmergeable,
            LAYER_DEPTH,
        );
        let tracked = self.tracks_damage && !self.checking;
        let plan = match tracked {
            true => {
                // The kept copy is the frame target, which is let go once it idles, and a frame
                // with another clear colour shows through it differently.
                if self.resources.filter_targets.frame.is_none()
                    || self.cleared != Some(clear_color)
                {
                    self.damage.invalidate();
                    self.cleared = Some(clear_color);
                }
                let whole: Vec<bool> = kept
                    .iter()
                    .map(|kept| matches!(kept, Kept::Fill(_)))
                    .collect();
                let layers = damage::layers(scene, &groups.of, &whole, &roots);
                self.damage.plan(
                    scene,
                    batches
                        .iter()
                        .map(|drawn| (&drawn.batch, drawn.chain.as_slice())),
                    &layers,
                    self.frame_size,
                    self.atlas.removals(),
                    backdropped,
                )
            }
            false => damage::Plan::whole(kept.len()),
        };
        if !self.checking {
            gpui::frame_stats::record_damage(match plan.damage {
                Damage::Whole => 1.,
                Damage::Partial(rect) => {
                    let frame = Rect::frame(self.frame_size).area().max(1);
                    rect.area() as f32 / frame as f32
                }
                Damage::Unchanged => 0.,
            });
        }
        // A frame drawn to check another is drawn straight into a texture a backdrop can sample.
        let mirrored = !self.checking && (backdropped || plan.keep);
        let main_view = match mirrored {
            true => self.filter_view(FilterTarget::Frame),
            false => frame_view.clone(),
        };

        // A frame the last one already shows is only copied to the window.
        if plan.damage != Damage::Unchanged {
            let frame = PrerenderedLayer {
                scene,
                batches: &batches,
                kept: &kept,
                instance_bindings: &instance_bindings,
                plan: &plan,
            };
            let prerendered = self.prerender_layers(
                &mut encoder,
                &frame,
                &roots,
                &mut composited,
                &mut instance_offset,
            )?;

            gpui::frame_stats::count_pass();
            // A frame that draws only its damage loads the kept copy and clears the damage, as a
            // whole frame clears its target.
            let load = match plan.damage {
                Damage::Partial(_) => wgpu::LoadOp::Load,
                _ => wgpu::LoadOp::Clear(clear_color),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &main_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
            self.restrict(&mut pass, plan.need_of(None));
            if let Damage::Partial(_) = plan.damage {
                let resources = self.resources();
                pass.set_pipeline(&resources.pipelines.clear);
                pass.set_blend_constant(clear_color);
                pass.set_bind_group(1, &resources.instance_bind_groups.instances, &[]);
                pass.draw(0..4, 0..1);
            }

            if DEPTH_PREPASS {
                self.draw_instances(
                    &instance_bindings.quads,
                    &self.resources().pipelines.opaque_quads,
                    instance_range(0..scene.quads.len()),
                    &mut pass,
                );
            }

            // Where the pass in hand is drawing: the frame, or the layer being filled when one
            // is open. Anything that has to break the pass and resume it has to resume it here,
            // or its primitives land in the window while the rest of the frame is still being
            // assembled somewhere else.
            let mut target = main_view.clone();
            let mut stack: Vec<usize> = Vec::new();
            // What each open layer will be composited through: neighbours that ask for the same
            // filter share one target, so a list of separately blurred rows costs one pass, not one
            // per row.
            let mut spans: Vec<Bounds<ScaledPixels>> = Vec::new();
            let viewport_width = self.frame_size.0 as f32;
            let viewport_height = self.frame_size.1 as f32;
            let mut quad_cursor: u32 = 0;
            for (at, drawn) in batches.iter().enumerate() {
                let batch = &drawn.batch;
                // A layer drawn ahead of the frame is composited where its first batch was, in
                // place of all of them. One the damage does not reach was not drawn at all.
                if let Some(root) = drawn.chain.first().copied()
                    && roots[root]
                {
                    while let Some(index) = stack.pop() {
                        let layer = scene.effects[index];
                        let clip = spans.pop().unwrap_or_else(|| layer.destination_clip());
                        if plan.skip[index] {
                            continue;
                        }
                        drop(pass);
                        let need = plan.need_of(stack.last().copied());
                        (pass, target) = self.close_top(
                            &mut encoder,
                            layer,
                            clip,
                            stack.len(),
                            &main_view,
                            kept[index].fill(),
                            need,
                            &mut instance_offset,
                        )?;
                    }
                    if let PrimitiveBatch::Quads(range) = batch {
                        quad_cursor += range.len() as u32;
                    }
                    if !std::mem::replace(&mut composited[root], true)
                        && let Some(result) = prerendered[root].as_ref()
                    {
                        self.composite_layer(
                            &result.view,
                            result.scissor,
                            result.composite,
                            &result.params,
                            &mut pass,
                        );
                    }
                    continue;
                }

                let mut wanted = drawn.chain.clone();
                // A layer kept from the last frame is not opened at all: its parents are, and it
                // is composited into whichever of them draws, from its texture, in place of its
                // batches.
                let hit = wanted.last().and_then(|index| match kept[*index] {
                    Kept::Hit(at) => Some((*index, at)),
                    _ => None,
                });
                if hit.is_some() {
                    wanted.pop();
                }

                let shared = stack
                    .iter()
                    .zip(wanted.iter())
                    .take_while(|(open, next)| open == next)
                    .count();

                let mut merged = false;
                while stack.len() > shared {
                    if stack.len() == shared + 1 && wanted.len() == stack.len() {
                        let (open, next) = (stack[shared], wanted[shared]);
                        debug_assert_eq!(
                            groups.merges[at],
                            scene.effects[open].can_merge_with(&scene.effects[next])
                                && matches!(kept[open], Kept::Live)
                                && matches!(kept[next], Kept::Live),
                            "the frame merges layers as damage tracking planned"
                        );
                        if groups.merges[at]
                            && let Some(span) = spans.last_mut()
                        {
                            stack[shared] = next;
                            *span = span.union(&scene.effects[next].destination_clip());
                            merged = true;
                            break;
                        }
                    }

                    let index = stack.pop().expect("the stack is not empty");
                    let layer = scene.effects[index];
                    let clip = spans.pop().unwrap_or_else(|| layer.destination_clip());
                    if plan.skip[index] {
                        continue;
                    }
                    drop(pass);
                    let need = plan.need_of(stack.last().copied());
                    (pass, target) = self.close_top(
                        &mut encoder,
                        layer,
                        clip,
                        stack.len(),
                        &main_view,
                        kept[index].fill(),
                        need,
                        &mut instance_offset,
                    )?;
                }

                for index in wanted.iter().skip(shared + usize::from(merged)) {
                    if stack.len() >= LAYER_DEPTH {
                        break;
                    }
                    let layer = scene.effects[*index];
                    let depth = stack.len();
                    stack.push(*index);
                    spans.push(layer.destination_clip());
                    // A layer the damage does not reach opens and closes with nothing drawn, so
                    // the layers around it open and merge as they do in a whole frame.
                    if plan.skip[*index] {
                        continue;
                    }
                    drop(pass);
                    target = self.filter_view(FilterTarget::Layer(depth));
                    pass = self.resume_pass(
                        &mut encoder,
                        "layer_pass",
                        &target,
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        plan.need[*index],
                    );
                }

                let open = stack.last().copied();
                let skipped = open.is_some_and(|index| plan.skip[index]);
                let need = plan.need_of(open);

                if let Some((index, at)) = hit {
                    if let PrimitiveBatch::Quads(range) = batch {
                        quad_cursor += range.len() as u32;
                    }
                    if !skipped && !std::mem::replace(&mut composited[index], true) {
                        self.composite_kept(scene, index, at, &mut instance_offset, &mut pass)?;
                    }
                    continue;
                }

                // Quad shaders assign each quad its own depth.
                // In every other batch type, the depth is fixed to the position of the quad cursor.
                if DEPTH_PREPASS {
                    let (minimum_depth, maximum_depth) =
                        if matches!(batch, PrimitiveBatch::Quads(_)) {
                            (0.0, 1.0)
                        } else {
                            let depth = quad_depth(quad_cursor, depth_scale);
                            (depth, depth)
                        };
                    pass.set_viewport(
                        0.0,
                        0.0,
                        viewport_width,
                        viewport_height,
                        minimum_depth,
                        maximum_depth,
                    );
                }
                if let PrimitiveBatch::Quads(range) = batch {
                    quad_cursor += range.len() as u32;
                }
                // Nothing this batch draws lands in what the target has to hold.
                if skipped || !plan.draws(at, need) {
                    continue;
                }

                let PrimitiveBatch::Backdrops(range) = batch else {
                    self.draw_plain_batch(
                        batch,
                        drawn.tiles.clone(),
                        &instance_bindings,
                        !stack.is_empty(),
                        &mut pass,
                    )?;
                    continue;
                };
                if !filtered {
                    continue;
                }
                let backdrops = &scene.backdrops[range.clone()];
                let sigma = backdrops
                    .iter()
                    .fold(0., |widest: f32, backdrop| widest.max(backdrop.blur));
                // A backdrop samples the blur only within its own bounds, so the passes are
                // scissored to the union of the batch's, grown by the kernel inside
                // `blur_source`. Blurring the whole frame for a strip of it made every frame
                // with a backdrop on it cost the full screen. A frame that draws only its damage
                // needs only the part of it the damage reaches.
                let clip = backdrops
                    .iter()
                    .map(|backdrop| backdrop.bounds)
                    .reduce(|union, bounds| union.union(&bounds))
                    .map(|clip| match need {
                        Some(need) => clip.intersect(&need.bounds()),
                        None => clip,
                    });
                if clip.is_some_and(|clip| clip.is_empty()) {
                    continue;
                }
                drop(pass);
                let source = self.backdrop_source(
                    &mut encoder,
                    &main_view,
                    stack.len(),
                    clip.map(|clip| clip.dilate(blur_margin(sigma))),
                    &mut instance_offset,
                )?;
                let blurred = self.blur_source(
                    &mut encoder,
                    &source,
                    false,
                    sigma,
                    clip,
                    &mut instance_offset,
                )?;
                pass = self.resume_pass(
                    &mut encoder,
                    "main_pass_continued",
                    &target,
                    wgpu::LoadOp::Load,
                    need,
                );

                self.draw_backdrops(
                    &instance_bindings.backdrops,
                    &blurred,
                    instance_range(range.clone()),
                    &mut pass,
                );
            }

            while let Some(index) = stack.pop() {
                let layer = scene.effects[index];
                let clip = spans.pop().unwrap_or_else(|| layer.destination_clip());
                if plan.skip[index] {
                    continue;
                }
                drop(pass);
                let need = plan.need_of(stack.last().copied());
                (pass, _) = self.close_top(
                    &mut encoder,
                    layer,
                    clip,
                    stack.len(),
                    &main_view,
                    kept[index].fill(),
                    need,
                    &mut instance_offset,
                )?;
            }
        }

        // The copy needs the formats to match, which they do unless the frame target was made
        // for another surface.
        let copy = frame_texture
            .filter(|_| mirrored)
            .zip(self.frame_texture())
            .filter(|(window, frame)| window.format() == frame.format());
        if let Some((window, frame)) = copy {
            encoder.copy_texture_to_texture(
                frame.as_image_copy(),
                window.as_image_copy(),
                window.size(),
            );
        } else if mirrored {
            let plain = self.write_instance_binding(
                "frame_blit_bind_group",
                &mut instance_offset,
                &[BlurParams::default()],
            )?;
            let blit = self.resources().pipelines.blit.clone();
            self.fullscreen_pass(
                &mut encoder,
                "frame_blit",
                &blit,
                &main_view,
                frame_view,
                &plain,
                None,
            );
        }

        if let (Some(index), Some(timer)) = (timed, self.gpu_timer.as_mut()) {
            timer.end(&mut encoder, index);
        }
        self.flush_instance_upload();
        let submit_start = gpui::frame_stats::start();
        let submission = self
            .resources()
            .queue
            .submit(std::iter::once(encoder.finish()));
        gpui::frame_stats::record(gpui::frame_stats::Phase::Submit, submit_start);
        if tracked {
            self.damage.commit(plan.keep);
        }
        self.drop_unused_blurred_layers();
        if let (Some(index), Some(timer)) = (timed, self.gpu_timer.as_mut()) {
            timer.submitted(index);
        }

        let now = self.frame_time;
        self.resources_mut().release_targets_idle_at(now);
        self.settle_instance_data(instance_offset, now);

        Ok(submission)
    }

    /// Closes the layer on top of the frame loop's stack, `depth` deep once it is off the stack:
    /// blurs it, resumes drawing into what it composites onto, which has to hold `need`, and
    /// composites it there. Returns the resumed pass and its target.
    #[allow(clippy::too_many_arguments)]
    fn close_top<'a>(
        &mut self,
        encoder: &'a mut wgpu::CommandEncoder,
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        depth: usize,
        main_view: &wgpu::TextureView,
        keep: Option<u64>,
        need: Option<Rect>,
        instance_offset: &mut u64,
    ) -> Result<(wgpu::RenderPass<'a>, wgpu::TextureView)> {
        let (onto, blurred, params, composite) = self.close_layer(
            encoder,
            layer,
            clip,
            depth,
            main_view,
            instance_offset,
            keep,
            None,
            need,
        )?;
        let mut pass = self.resume_pass(
            encoder,
            "layer_composite_pass",
            &onto,
            wgpu::LoadOp::Load,
            need,
        );
        self.composite_layer(
            &blurred,
            layer.destination_scissor_bounds(clip),
            composite,
            &params,
            &mut pass,
        );
        Ok((pass, onto))
    }

    /// Blurs a filtered layer that has just closed, when its filter asks for a blur, and
    /// returns the target it composites onto, the view it composites from and the parameters
    /// of the composite. `depth` is the layer's own nesting depth. `need` is what the target it
    /// composites onto has to hold, which is all the blur has to cover.
    #[allow(clippy::too_many_arguments)]
    fn close_layer(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        depth: usize,
        main_view: &wgpu::TextureView,
        instance_offset: &mut u64,
        keep: Option<u64>,
        drawn_into: Option<wgpu::TextureView>,
        need: Option<Rect>,
    ) -> Result<(
        wgpu::TextureView,
        wgpu::TextureView,
        InstanceBinding,
        Composite,
    )> {
        let source = drawn_into
            .unwrap_or_else(|| self.filter_view(FilterTarget::Layer(depth.min(LAYER_DEPTH - 1))));
        let onto = match depth.checked_sub(1) {
            Some(parent) => self.filter_view(FilterTarget::Layer(parent.min(LAYER_DEPTH - 1))),
            None => main_view.clone(),
        };
        let mut mask = mask_params(layer, clip);
        // A blur the cache keeps is drawn whole, and a transformed layer's blur is in the
        // coordinates of its source rather than those of what it composites onto.
        let blur_bounds = match (need, keep, layer.filter.transforms()) {
            (Some(need), None, false) => layer.blur_bounds(clip).intersect(&need.bounds()),
            _ => layer.blur_bounds(clip),
        };
        // A narrow blur leaves its pass down to the composite, which saves a pass of its own.
        let folded = match BlurPasses::for_sigma(layer.filter.blur) {
            BlurPasses::Gaussian(sigma) if layer.filter.blurs() => Some(sigma),
            _ => None,
        };
        let (blurred, composite) = match (folded, layer.filter.blurs()) {
            (Some(sigma), _) => {
                mask.pad = sigma;
                // A narrow blur the cache keeps is kept halfway, blurred across, and every frame
                // that composites it finishes it on the way, as this one does.
                let into = keep.map(|key| self.claim_blurred_layer(key, self.frame_size, [0., 0.]));
                let across = self.gaussian_across(
                    encoder,
                    &source,
                    sigma,
                    Some(blur_bounds),
                    into,
                    instance_offset,
                )?;
                (across, Composite::Blurred)
            }
            // A layer the cache keeps blurs into a texture of its own, which later frames
            // composite while the layer stays the same.
            (None, true) if let Some(key) = keep => {
                let pyramid = Pyramid::for_sigma(layer.filter.blur);
                let bounds = layer.blur_bounds(clip);
                let (size, origin) = match layer.filter.transforms() {
                    true => (self.frame_size, [0., 0.]),
                    false => self.cached_region(bounds, pyramid),
                };
                mask.texture_origin = origin;
                let into = self.claim_blurred_layer(key, size, origin);
                let blurred = self.pyramid_blur(
                    encoder,
                    &source,
                    Some((&into, mask.texture_origin)),
                    pyramid,
                    Some(bounds),
                    instance_offset,
                )?;
                (blurred, Composite::of(layer))
            }
            (None, true) => (
                self.blur_source(
                    encoder,
                    &source,
                    true,
                    layer.filter.blur,
                    Some(blur_bounds),
                    instance_offset,
                )?,
                Composite::of(layer),
            ),
            (None, false) => (source, Composite::of(layer)),
        };
        let params =
            self.write_instance_binding("layer_composite_bind_group", instance_offset, &[mask])?;
        Ok((onto, blurred, params, composite))
    }

    fn ensure_depth_texture(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.width() == width
            && depth_texture.texture.height() == height
        {
            return;
        }
        let usage = if self.transient_attachments {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage,
                view_formats: &[],
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(DepthTexture { texture, view });
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        Ok(InstanceBindings {
            backdrops: self.write_instance_binding(
                "backdrops_bind_group",
                instance_offset,
                &scene.backdrops,
            )?,
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shaders: self.write_instance_binding(
                "shaders_bind_group",
                instance_offset,
                &scene.shaders,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            path_tiles: self.write_path_tiles(scene, instance_offset)?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    /// The texture bind group that samples the offscreen target `view`, from
    /// `filter_bind_groups` when a pass has sampled it before.
    fn filter_bind_group(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        let cache = &self.resources().filter_bind_groups;
        if let Some(bind_group) = cache.borrow().get(view) {
            return bind_group.clone();
        }
        let bind_group = self.create_texture_bind_group("filter_bind_group", view);
        cache.borrow_mut().insert(view.clone(), bind_group.clone());
        bind_group
    }

    fn prepare_texture_bind_groups(&mut self, scene: &Scene) {
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        for batch in scene.batches() {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    /// The pipeline of a custom shader, compiled the first time a frame draws it. `None` means
    /// it failed to compile, which is logged once and leaves its instances undrawn.
    fn custom_pipeline(&mut self, shader: ShaderId) -> Option<wgpu::RenderPipeline> {
        if let Some(pipeline) = self.resources.pipelines.custom.get(&shader) {
            return pipeline.clone();
        }
        // A shader still compiling in the background is waited for rather than compiled again.
        let pipeline = match self.precompiling.remove(&shader) {
            Some(compiling) => compiling.join().ok(),
            None => self.create_custom_pipeline(shader),
        };
        self.resources
            .pipelines
            .custom
            .insert(shader, pipeline.clone());
        pipeline
    }

    fn create_custom_pipeline(&self, shader: ShaderId) -> Option<wgpu::RenderPipeline> {
        let Some(program) = gpui::shader_program(shader) else {
            log::error!("custom shader {} was never registered", shader.0);
            return None;
        };
        let resources = self.resources();
        let device = &resources.device;

        // The source was validated when it was registered, by the naga wgpu runs, so this
        // only catches what the device itself rejects.
        #[cfg(not(target_family = "wasm"))]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = compile_custom_pipeline(
            device,
            &resources.bind_group_layouts.shader_globals,
            &resources.bind_group_layouts.instances,
            &resources.pipelines.custom_target,
            self.custom_shader_transport(),
            &program,
        );
        #[cfg(not(target_family = "wasm"))]
        if let Some(error) = gpui::block_on(scope.pop()) {
            log::error!(
                "custom shader `{}` failed to compile: {error}",
                program.label
            );
            return None;
        }
        Some(pipeline)
    }

    /// The instance transport custom shaders are composed with on this device.
    fn custom_shader_transport(&self) -> &'static str {
        match self.uses_texture_instance_data {
            true => CUSTOM_SHADER_WEBGL_TRANSPORT,
            false => gpui::SHADER_STORAGE_TRANSPORT,
        }
    }

    /// Starts compiling every custom shader registered since the last frame on a thread of its
    /// own, so the frame that first draws one finds it ready. A driver takes tens of
    /// milliseconds over a pipeline, which the fullscreen player's first frame used to pay.
    fn precompile_custom_shaders(&mut self) {
        if cfg!(target_family = "wasm") {
            return;
        }
        while let Some(program) = gpui::shader_program(ShaderId(self.shaders_seen)) {
            self.shaders_seen += 1;
            let id = program.id;
            let resources = self.resources();
            let device = resources.device.clone();
            let globals = resources.bind_group_layouts.shader_globals.clone();
            let instances = resources.bind_group_layouts.instances.clone();
            let target = resources.pipelines.custom_target.clone();
            let transport = self.custom_shader_transport();
            let compiling = std::thread::Builder::new()
                .name("gpui-shader".into())
                .spawn(move || {
                    compile_custom_pipeline(
                        &device, &globals, &instances, &target, transport, &program,
                    )
                });
            if let Ok(compiling) = compiling {
                self.precompiling.insert(id, compiling);
            }
        }
    }
    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = byte_len.max(16);
        // Both transports bind the whole instance data and the shader indexes it
        // absolutely, so each allocation must start on a whole instance (a stride
        // multiple) and a whole texel or copy unit. On the texture transport it must
        // also end on a texel boundary, so the zero padding of its final partial
        // texel cannot overlap the next allocation.
        let alignment = least_common_multiple(self.instance_data_alignment, stride);
        match self.uses_texture_instance_data {
            true => (
                alignment,
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            ),
            false => (alignment, size),
        }
    }

    /// The most space `instances` can take up, including alignment padding.
    fn instance_allocation_bound<T>(&self, instances: &[T]) -> u64 {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, std::mem::size_of_val(instances) as u64);
        alignment + allocation_size
    }

    /// Grows the instance data up front if `size` more bytes won't fit, so the
    /// allocations that follow land in the same buffer or texture.
    fn reserve_instance_data(&mut self, instance_offset: &mut u64, size: u64) -> Result<()> {
        if *instance_offset + size > self.instance_data_capacity {
            self.grow_instance_data(size)?;
            *instance_offset = 0;
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;
        let first_instance =
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?;

        if !data.is_empty() {
            match &self.resources().instance_data {
                InstanceData::Storage(_) => self.stage_instance_upload(offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(self.resources(), offset, data)
                }
            }
        }
        Ok(InstanceAllocation { first_instance })
    }

    /// Queues `data` for the instance buffer at `offset`, which lies at or past the end of
    /// what is already queued, as allocations only move forward until the buffer is replaced.
    fn stage_instance_upload(&mut self, offset: u64, data: &[u8]) {
        if self.instance_upload.is_empty() {
            self.instance_upload_start = offset;
        }
        let at = (offset - self.instance_upload_start) as usize;
        self.instance_upload.resize(at, 0);
        self.instance_upload.extend_from_slice(data);
    }

    /// Uploads the queued instance records that differ from what the buffer already holds, a
    /// run of blocks per `write_buffer`. Runs before the frame is submitted and before the
    /// instance buffer is replaced.
    fn flush_instance_upload(&mut self) {
        if self.instance_upload.is_empty() {
            return;
        }
        let padded =
            (self.instance_upload.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        self.instance_upload.resize(padded as usize, 0);
        let resources = &self.resources;
        if let InstanceData::Storage(buffer) = &resources.instance_data {
            let start = self.instance_upload_start;
            let held: &[u8] = match self.uploaded_start == start {
                true => &self.uploaded,
                false => &[],
            };
            for run in changed_runs(&self.instance_upload, held) {
                resources.queue.write_buffer(
                    buffer,
                    start + run.start as u64,
                    &self.instance_upload[run],
                );
            }
        }
        std::mem::swap(&mut self.uploaded, &mut self.instance_upload);
        self.uploaded_start = self.instance_upload_start;
        self.instance_upload.clear();
    }

    fn write_instance_binding<T>(
        &mut self,
        _label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let allocation = self.write_instance_data(instance_offset, instances)?;
        Ok(InstanceBinding {
            bind_group: self.resources().instance_bind_groups.instances.clone(),
            first_instance: allocation.first_instance,
        })
    }

    /// Bind groups over the whole of `instance_data`, for [`InstanceBindGroups`].
    fn create_instance_bind_groups(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        instance_data: &InstanceData,
    ) -> InstanceBindGroups {
        let resource = || match instance_data {
            InstanceData::Storage(buffer) => buffer.as_entire_binding(),
            InstanceData::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
        };
        let instances = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instances_bind_group"),
            layout: &layouts.instances,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: resource(),
            }],
        });
        // The storage transport binds the tiles, curves and paints separately, all three
        // over the same buffer; the texture transport reads them from the one texture.
        let bindings = match instance_data {
            InstanceData::Storage(_) => 0..3,
            InstanceData::Texture { .. } => 0..1,
        };
        let entries = bindings
            .map(|binding| wgpu::BindGroupEntry {
                binding,
                resource: resource(),
            })
            .collect::<SmallVec<[_; 3]>>();
        let path_tiles = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path_tiles_bind_group"),
            layout: &layouts.path_tiles,
            entries: &entries,
        });
        InstanceBindGroups {
            instances,
            path_tiles,
        }
    }

    fn write_path_tiles(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<PathTileBinding> {
        let mut paint_data = Vec::with_capacity(scene.paths.len());
        let mut curve_data = Vec::new();
        let mut tile_data = Vec::new();
        for path in &scene.paths {
            path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
        }

        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let reserved = self.instance_allocation_bound(&paint_data)
            + self.instance_allocation_bound(&curve_data)
            + self.instance_allocation_bound(&tile_data);
        self.reserve_instance_data(instance_offset, reserved)?;

        let paints = self.write_instance_data(instance_offset, &paint_data)?;
        let curves = self.write_instance_data(instance_offset, &curve_data)?;
        let tiles = self.write_instance_data(instance_offset, &tile_data)?;

        Ok(PathTileBinding {
            tiles: InstanceBinding {
                bind_group: self.resources().instance_bind_groups.path_tiles.clone(),
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        self.replace_instance_data(capacity);
        Ok(())
    }

    /// Shrinks the instance data once every frame over the last `INSTANCE_DATA_SETTLE` has
    /// needed under a quarter of it. `used` is what the frame just submitted wrote, and the
    /// new capacity keeps twice the peak so the next busy frame does not grow it straight back.
    fn settle_instance_data(&mut self, used: u64, now: Instant) {
        self.instance_data_peak = self.instance_data_peak.max(used);
        if now.duration_since(self.instance_data_window) < INSTANCE_DATA_SETTLE {
            return;
        }
        let peak = std::mem::take(&mut self.instance_data_peak);
        self.instance_data_window = now;

        let capacity = (peak * 2)
            .next_power_of_two()
            .max(INITIAL_INSTANCE_DATA_SIZE)
            .min(self.max_instance_data_size);
        if peak * 4 > self.instance_data_capacity || capacity >= self.instance_data_capacity {
            return;
        }
        log::debug!(
            "instance data shrunk from {} to {capacity}",
            self.instance_data_capacity
        );
        self.replace_instance_data(capacity);
    }

    /// Swaps the instance data for a fresh allocation of at least `capacity` bytes.
    fn replace_instance_data(&mut self, capacity: u64) {
        // Records queued for the old buffer still belong to bindings made earlier in the frame.
        self.flush_instance_upload();
        let uses_texture_instance_data = self.uses_texture_instance_data;
        let resources = self.resources_mut();
        if uses_texture_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
        // A new buffer holds nothing the next upload can leave out.
        self.uploaded.clear();
        let resources = &mut self.resources;
        resources.instance_bind_groups = Self::create_instance_bind_groups(
            &resources.device,
            &resources.bind_group_layouts,
            &resources.instance_data,
        );
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.discard_held_frame();
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;
        self.discard_held_frame();

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_mode_changed = alpha_mode != self.surface_config.alpha_mode;

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_mode_changed {
            core.rebuild_pipelines(self.surface_config.format, alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    /// Frees offscreen targets that no frame has drawn through for `IDLE_RELEASE`. Every frame
    /// checks this itself, so a caller only needs it for a window that has stopped drawing.
    pub fn release_idle_targets(&mut self) {
        let Some(core) = self.core_mut() else {
            return;
        };
        let resources = &mut core.resources;
        resources.release_targets_idle_at(Instant::now());
        // A dropped texture is only freed when the device is next maintained, which a frame
        // does on submit. With no frame coming, the device is polled here instead, which also
        // frees whatever the last frame released.
        if let Err(error) = resources.device.poll(wgpu::PollType::Poll) {
            warn!("Failed to poll device after releasing idle targets: {error:?}");
        }
    }

    /// Frees every offscreen target the renderer keeps, used a moment ago or not, for a window
    /// that goes to the background or whose system is short of memory. A frame that needs a
    /// target makes it again.
    pub fn release_offscreen_targets(&mut self) {
        let Some(core) = self.core_mut() else {
            return;
        };
        core.release_targets();
        // A dropped texture is only freed when the device is next maintained, which a frame
        // does on submit. With no frame coming, the device is polled here instead.
        if let Err(error) = core.resources.device.poll(wgpu::PollType::Poll) {
            warn!("Failed to poll device after releasing offscreen targets: {error:?}");
        }
    }

    pub fn destroy(&mut self) {
        self.held_frame = None;
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        self.held_frame = None;
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let instance = WgpuContext::instance(Some(Box::new(window.clone())));
            let surface = create_surface(&instance, window_handle.as_raw())?;
            let new_context = WgpuContext::new_rejecting_software(
                instance,
                &surface,
                &config,
                self.compositor_gpu,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
struct HeadlessRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl HeadlessRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<HeadlessRenderTarget>,
    observed_error_generation: u64,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        Self::with_alpha_mode(wgpu::CompositeAlphaMode::Opaque)
    }

    /// A renderer that draws as it would for a surface compositing premultiplied colours, the
    /// mode a transparent window takes, so tests can cover both of the shaders' alpha paths.
    #[cfg(test)]
    fn new_premultiplied() -> anyhow::Result<Self> {
        Self::with_alpha_mode(wgpu::CompositeAlphaMode::PreMultiplied)
    }

    /// A renderer that draws each frame over a kept copy of the last, redrawing only what
    /// changed, as a window's does.
    #[cfg(test)]
    pub(crate) fn tracking_damage() -> anyhow::Result<Self> {
        let mut renderer = Self::new()?;
        renderer.core.tracks_damage = true;
        Ok(renderer)
    }

    /// What the last frame drew.
    #[cfg(test)]
    pub(crate) fn last_damage(&self) -> Option<Damage> {
        self.core.damage.last()
    }

    fn with_alpha_mode(alpha_mode: wgpu::CompositeAlphaMode) -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        let atlas = Arc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(&context, atlas, target_format, alpha_mode);

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        let texture = self
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_target = Some(HeadlessRenderTarget { texture, view });
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let view = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?
            .view
            .clone();
        self.core
            .render_frame(scene, &view, None, size, wgpu::Color::BLACK)?;
        Ok(())
    }

    /// Copies the current render target back to the CPU. Dimensions come from the
    /// target texture itself, so the copy can never disagree with what was rendered.
    fn read_image(&mut self) -> anyhow::Result<image::RgbaImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Headless render target row size overflowed"))?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| anyhow::anyhow!("Headless padded row size overflowed"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| anyhow::anyhow!("Headless readback buffer size overflowed"))?;
        anyhow::ensure!(
            buffer_size <= self.core.resources.device.limits().max_buffer_size,
            "Headless readback buffer size {buffer_size} exceeds maximum buffer size {}",
            self.core.resources.device.limits().max_buffer_size
        );
        let readback_buffer = self
            .core
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_readback_buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.core
                .resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("headless_readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .core
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Headless readback receiver was dropped before mapping completed");
                }
            });
        self.core
            .resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| anyhow::anyhow!("Failed to wait for headless rendering: {error}"))?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| anyhow::anyhow!("Failed to receive headless mapping result: {error}"))?
            .map_err(|error| anyhow::anyhow!("Failed to map headless readback buffer: {error}"))?;
        self.check_gpu_errors()?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .map_err(|_| anyhow::anyhow!("Headless image size exceeds addressable memory"))?;
        let mut pixels = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            pixels.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if self.core.target_format == wgpu::TextureFormat::Bgra8Unorm {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }

        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("Failed to create image from headless pixel data"))
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.render(scene, size)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }
}

/// Which pipeline draws a closed layer back into what it was opened over. Each one runs what
/// the layer needs and nothing more, since the composite of a layer the size of the frame runs
/// its fragment shader for every pixel of the frame.
#[derive(Clone, Copy, PartialEq)]
enum Composite {
    /// The layer sits on the frame's pixel grid, and neither fades nor rounds: each pixel
    /// copies its texel.
    Copy,
    /// The layer neither fades nor rounds, and goes back through a scale or a translation.
    Moved,
    /// The layer fades towards its edges or is clipped to rounded corners.
    Masked,
    /// The layer has been blurred across only, and the composite blurs it down.
    Blurred,
}

impl Composite {
    fn of(layer: LayerEffect) -> Self {
        match (layer.filter.transforms(), layer.filter.masks()) {
            (false, false) => Self::Copy,
            (true, false) => Self::Moved,
            (_, true) => Self::Masked,
        }
    }
}

/// A batch of the frame and what drawing it needs to know ahead of the frame loop.
struct FrameBatch {
    batch: PrimitiveBatch,
    /// The batch's path tiles among the frame's, for a batch of paths.
    tiles: Range<usize>,
    /// The filtered layers the batch is drawn in, outermost first.
    chain: Vec<usize>,
}

/// What drawing layers ahead of the frame reads of the frame.
struct PrerenderedLayer<'a> {
    scene: &'a Scene,
    batches: &'a [FrameBatch],
    kept: &'a [Kept],
    instance_bindings: &'a InstanceBindings,
    /// What the frame draws of each layer.
    plan: &'a damage::Plan,
}

/// A layer drawn ahead of the frame, left to composite where the frame reaches it.
struct Prerendered {
    view: wgpu::TextureView,
    scissor: Bounds<ScaledPixels>,
    composite: Composite,
    params: InstanceBinding,
}

/// The frame's batches in drawing order, each with its path tiles and its layers.
fn frame_batches(scene: &Scene, filtered: bool) -> Vec<FrameBatch> {
    let mut tiles = 0;
    scene
        .batches()
        .map(|batch| {
            let start = tiles;
            if let PrimitiveBatch::Paths(range) = &batch {
                tiles += scene.paths[range.clone()]
                    .iter()
                    .map(PaintedPath::tile_count)
                    .sum::<usize>();
            }
            let chain = filtered
                .then(|| scene.filtered(scene.batch_order(&batch)))
                .flatten()
                .map(|index| scene.filter_chain(index))
                .unwrap_or_default();
            FrameBatch {
                batch,
                tiles: start..tiles,
                chain,
            }
        })
        .collect()
}

/// Whether the layer at `index` can be drawn ahead of the frame: a layer of the frame itself,
/// not inside another, whose whole tree can, see [`prerenderable_tree`].
fn prerenderable(scene: &Scene, kept: &[Kept], index: usize) -> bool {
    scene.effects[index].parent.is_none()
        && !matches!(kept[index], Kept::Hit(_))
        && prerenderable_tree(scene, kept, index)
}

/// Whether the layer at `index` and every layer inside it can be drawn ahead of the frame: none
/// samples anything the frame draws, so no backdrop, and a blurred one only when the cache keeps
/// it, so its blur has a texture of its own rather than the targets the next layer's reuses. A
/// layer inside that the cache has is composited from it.
fn prerenderable_tree(scene: &Scene, kept: &[Kept], index: usize) -> bool {
    let layer = &scene.effects[index];
    if layer.filter.blurs() && !matches!(kept[index], Kept::Fill(_)) && !own_blur(layer) {
        return false;
    }
    let orders = layer.start..layer.end;
    let foreign = !within(&scene.backdrops, &orders, |item| item.order).is_empty()
        || !within(&scene.surfaces, &orders, |item| item.order).is_empty()
        || !within(&scene.native_views, &orders, |item| item.order).is_empty();
    if foreign {
        return false;
    }
    (0..scene.effects.len())
        .filter(|child| scene.effects[*child].parent == Some(index))
        .all(|child| matches!(kept[child], Kept::Hit(_)) || prerenderable_tree(scene, kept, child))
}

/// Whether a blurred layer the cache does not key can still blur into a texture of its own: a
/// wide blur, which writes back to the layer's texture. A narrow blur uses shared scratch.
fn own_blur(layer: &LayerEffect) -> bool {
    layer.filter.blurs()
        && matches!(
            BlurPasses::for_sigma(layer.filter.blur),
            BlurPasses::Pyramid(_)
        )
}

/// What the cache makes of a filtered layer this frame.
#[derive(Clone, Copy)]
enum Kept {
    /// Drawn as every frame draws it.
    Live,
    /// Drawn, and its blur kept under this key for the next frame.
    Fill(u64),
    /// Composited from the kept layer at this index of `blurred_layers`.
    Hit(usize),
    /// One the cache would keep but has no room for this frame. It is drawn as every frame draws
    /// it, but alone, as a kept layer is, so it looks the same whether or not it was kept.
    Spill,
}

impl Kept {
    /// The key a layer's blur is kept under, when it is kept.
    fn fill(self) -> Option<u64> {
        match self {
            Self::Fill(key) => Some(key),
            Self::Live | Self::Hit(_) | Self::Spill => None,
        }
    }
}

/// What a filtered layer draws, under its blur and clip, for the cache to recognise it by in a
/// later frame. `None` for a layer the cache does not keep: one that holds another layer, a
/// backdrop or a path, whose tiles index into buffers that change from frame to frame.
///
/// A layer that does not blur is kept only when the frame itself holds it, since it is then
/// drawn ahead of the frame into a texture of its own; inside another layer it would be drawn
/// into a target the next layer reuses. Such a layer is worth keeping for what it costs to draw
/// again, an animated field that only steps a few times a second, while every frame around it
/// moves.
///
/// A narrow blur is kept only when neither it nor the layer around it has a neighbour it could
/// share a target with. A kept layer never shares one, and a layer composited from the cache is
/// not opened, which lets the layer around it share one where it could not before. Either would
/// change what the frame looks like.
fn layer_key(scene: &Scene, index: usize, frame_size: (u32, u32)) -> Option<u64> {
    let layer = &scene.effects[index];
    let blurred = layer.filter.blurs();
    let wide = blurred
        && matches!(
            BlurPasses::for_sigma(layer.filter.blur),
            BlurPasses::Pyramid(_)
        );
    if !blurred && layer.parent.is_some() {
        return None;
    }
    let partnered = |index: usize| {
        let layer = &scene.effects[index];
        scene.effects.iter().enumerate().any(|(other, effect)| {
            other != index
                && effect.parent == layer.parent
                && (layer.can_merge_with(effect) || effect.can_merge_with(layer))
        })
    };
    if blurred && !wide && (partnered(index) || layer.parent.is_some_and(partnered)) {
        return None;
    }
    if scene
        .effects
        .iter()
        .any(|other| other.parent == Some(index))
    {
        return None;
    }
    let orders = layer.start..layer.end;
    let foreign = !within(&scene.backdrops, &orders, |item| item.order).is_empty()
        || (0..scene.paths.len()).any(|path| {
            orders.contains(&scene.batch_order(&PrimitiveBatch::Paths(path..path + 1)))
        })
        || !within(&scene.surfaces, &orders, |item| item.order).is_empty()
        || !within(&scene.native_views, &orders, |item| item.order).is_empty();
    if foreign {
        return None;
    }

    let mut hasher = collections::FxHasher::default();
    frame_size.hash(&mut hasher);
    layer.filter.blur.to_bits().hash(&mut hasher);
    // A transformed blur must sample the full-size image.
    layer.filter.transforms().hash(&mut hasher);
    let bounds = layer.blur_bounds(layer.destination_clip());
    for edge in [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
    ] {
        edge.to_bits().hash(&mut hasher);
    }
    hash_drawn(
        &mut hasher,
        within(&scene.quads, &orders, |item| item.order),
    );
    hash_drawn(
        &mut hasher,
        within(&scene.shadows, &orders, |item| item.order),
    );
    hash_drawn(
        &mut hasher,
        within(&scene.underlines, &orders, |item| item.order),
    );
    let monochrome = within(&scene.monochrome_sprites, &orders, |item| item.order);
    hash_drawn(&mut hasher, monochrome);
    let subpixel = within(&scene.subpixel_sprites, &orders, |item| item.order);
    hash_drawn(&mut hasher, subpixel);
    let polychrome = within(&scene.polychrome_sprites, &orders, |item| item.order);
    hash_drawn(&mut hasher, polychrome);
    // A custom shader reads nothing outside its instance, so two that match draw the same.
    let shaders = within(&scene.shaders, &orders, |item| item.order);
    hash_drawn(&mut hasher, shaders);
    Some(hasher.finish())
}

/// The run of `items`, sorted by draw order, whose orders fall in `orders`.
fn within<'a, T>(
    items: &'a [T],
    orders: &Range<gpui::DrawOrder>,
    order: impl Fn(&T) -> gpui::DrawOrder,
) -> &'a [T] {
    let start = items.partition_point(|item| order(item) < orders.start);
    let end = items.partition_point(|item| order(item) < orders.end);
    &items[start..end.max(start)]
}

/// Hashes primitives as the GPU reads them, but for the draw order each one starts with, which
/// another frame can hand out differently for the same picture.
fn hash_drawn<T: Copy>(hasher: &mut impl Hasher, items: &[T]) {
    let size = std::mem::size_of::<T>();
    items.len().hash(hasher);
    // SAFETY: primitives are `repr(C)` plain data the renderer uploads byte for byte.
    let bytes = unsafe {
        std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
    };
    for item in bytes.chunks_exact(size) {
        hasher.write(&item[std::mem::size_of::<gpui::DrawOrder>()..]);
    }
}

/// How far around a blurred area its source has to hold what lies under it.
fn blur_margin(sigma: f32) -> ScaledPixels {
    BlurPasses::for_sigma(sigma).source_margin()
}

fn mask_params(layer: LayerEffect, destination_span: Bounds<ScaledPixels>) -> MaskParams {
    let source_bounds = if layer.filter.transforms() {
        layer.source_bounds
    } else {
        destination_span
    };
    MaskParams {
        source_bounds: [
            source_bounds.origin.x.0,
            source_bounds.origin.y.0,
            source_bounds.size.width.0,
            source_bounds.size.height.0,
        ],
        // WGPU has historically based fade_edges on the blur-expanded layer bounds.
        fade_bounds: [
            layer.source_bounds.origin.x.0,
            layer.source_bounds.origin.y.0,
            layer.source_bounds.size.width.0,
            layer.source_bounds.size.height.0,
        ],
        transform_origin: [layer.transform_origin.x.0, layer.transform_origin.y.0],
        translation: [layer.filter.translate.x.0, layer.filter.translate.y.0],
        scale: layer.filter.scale,
        fade_top: layer.filter.fade_top,
        fade_bottom: layer.filter.fade_bottom,
        fade_left: layer.filter.fade_left,
        fade_right: layer.filter.fade_right,
        pad: 0.0,
        clip: [
            layer.filter.clip.origin.x.0,
            layer.filter.clip.origin.y.0,
            layer.filter.clip.size.width.0,
            layer.filter.clip.size.height.0,
        ],
        corners: [
            layer.filter.corners.top_left.0,
            layer.filter.corners.top_right.0,
            layer.filter.corners.bottom_right.0,
            layer.filter.corners.bottom_left.0,
        ],
        corner_smoothing: layer.filter.corner_smoothing,
        opacity: layer.filter.opacity,
        texture_origin: [0., 0.],
    }
}

/// The size of the blocks instance records are compared and uploaded in.
const UPLOAD_BLOCK: usize = 4096;

/// How many unchanged blocks a run of changed ones takes in rather than ending, since every
/// `write_buffer` stages a buffer of its own.
const UPLOAD_GAP: usize = 4;

/// The byte ranges of `new` to upload over a buffer that holds `held`: whole blocks that differ
/// from it or reach past it, joined into runs across short gaps. Every range starts and ends on a
/// multiple of four bytes, as `new` does.
fn changed_runs(new: &[u8], held: &[u8]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (block, bytes) in new.chunks(UPLOAD_BLOCK).enumerate() {
        let start = block * UPLOAD_BLOCK;
        let end = start + bytes.len();
        if held.get(start..end) == Some(bytes) {
            continue;
        }
        match runs.last_mut() {
            Some(run) if start - run.end <= UPLOAD_GAP * UPLOAD_BLOCK => run.end = end,
            _ => runs.push(start..end),
        }
    }
    runs
}

/// A frame size divided by `shrink` and rounded up, so a blur level covers the whole frame.
fn shrunk(size: (u32, u32), shrink: u32) -> (u32, u32) {
    (size.0.div_ceil(shrink), size.1.div_ceil(shrink))
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite, PathCurve,
        PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite,
        Underline, linear_color_stop, linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(target_os = "linux")]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            corner_smoothing: 0.0,
            pad: 0,
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    #[cfg(target_os = "linux")]
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    #[cfg(target_os = "linux")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "linux")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    #[cfg(target_os = "linux")]
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_custom_shaders_between_quads() -> anyhow::Result<()> {
        let shader = gpui::Shader::new(gpui::ShaderSource::new(
            "flat",
            "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
        ))?;
        let bounds = Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 32.0.into(),
                height: 32.0.into(),
            },
        };
        let instance = |shader: gpui::ShaderId| gpui::ShaderQuad {
            order: 0,
            shader,
            opacity: 1.0,
            time: 0.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::all(16.0.into()),
            scale_factor: 1.0,
            pad: [0; 3],
            params: [0.0; 16],
            colors: [[0.0; 4], [0.0, 0.0, 1.0, 1.0], [0.0; 4], [0.0; 4]],
        };

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::red()));
        scene.insert_primitive(instance(shader.id()));
        scene.insert_primitive(solid_quad(24.0, 0.0, 40.0, 32.0, gpui::red()));
        let mut unknown = instance(gpui::ShaderId(u32::MAX));
        unknown.bounds.origin.x = 40.0.into();
        unknown.content_mask.bounds.origin.x = 40.0.into();
        scene.insert_primitive(unknown);
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_pixel(&image, 12, 16, BLUE);
        assert_pixel(&image, 1, 1, RED);
        assert_pixel(&image, 28, 16, RED);
        assert_pixel(&image, 56, 16, RED);
        Ok(())
    }

    /// A custom shader reads its own globals, so a translucent one blends the same in either
    /// alpha mode with a path in the frame moving the renderer's own globals.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_blends_translucent_custom_shaders_in_both_alpha_modes()
    -> anyhow::Result<()> {
        let shader = gpui::Shader::new(gpui::ShaderSource::new(
            "veil",
            "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
        ))?;
        let bounds = Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 32.0.into(),
                height: 32.0.into(),
            },
        };
        let mut path = gpui::PathBuilder::fill();
        path.move_to(gpui::point(gpui::px(40.), gpui::px(0.)));
        path.line_to(gpui::point(gpui::px(64.), gpui::px(0.)));
        path.line_to(gpui::point(gpui::px(64.), gpui::px(32.)));
        path.close();
        let path = path.build()?;
        let mask = ContentMask {
            bounds: gpui::Bounds::new(
                gpui::point(gpui::px(0.), gpui::px(0.)),
                gpui::size(gpui::px(64.), gpui::px(32.)),
            ),
        };

        for mut renderer in [
            WgpuHeadlessRenderer::new()?,
            WgpuHeadlessRenderer::new_premultiplied()?,
        ] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::blue()));
            scene.insert_primitive(gpui::PaintedPath::new(
                path.clone(),
                1.0,
                mask,
                gpui::red().into(),
            ));
            scene.insert_primitive(gpui::ShaderQuad {
                order: 0,
                shader: shader.id(),
                opacity: 1.0,
                time: 0.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
                scale_factor: 1.0,
                pad: [0; 3],
                params: [0.0; 16],
                colors: [[0.0; 4], [1.0, 1.0, 1.0, 0.5], [0.0; 4], [0.0; 4]],
            });
            scene.finish();

            let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
            assert_pixel(&image, 16, 16, [128, 128, 255, 255]);
            assert_pixel(&image, 60, 4, RED);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_captures_each_requested_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, forcing readback to strip copy-row padding.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let too_large = renderer.core.max_texture_size as i32 + 1;

        for size in [
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn custom_shader_webgl_transport_is_valid_wgsl() {
        let source = format!(
            "{}\n{}\nfn shade(input: ShaderInput) -> vec4<f32> {{ return input.colors[0]; }}",
            gpui::SHADER_PRELUDE,
            CUSTOM_SHADER_WEBGL_TRANSPORT,
        );
        assert!(!source.contains("var<storage"));
        validate_wgsl(&source, naga::valid::Capabilities::empty());
        assert_eq!(std::mem::size_of::<gpui::ShaderQuad>(), 13 * 16);
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_STORAGE_BUFFER_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 42 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 36 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
        assert_eq!(std::mem::size_of::<MaskParams>(), 30 * 4);
        assert_eq!(std::mem::align_of::<MaskParams>(), 8);
        assert_eq!(std::mem::offset_of!(MaskParams, source_bounds), 0);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_bounds), 16);
        assert_eq!(std::mem::offset_of!(MaskParams, transform_origin), 32);
        assert_eq!(std::mem::offset_of!(MaskParams, translation), 40);
        assert_eq!(std::mem::offset_of!(MaskParams, scale), 48);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_top), 52);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_bottom), 56);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_left), 60);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_right), 64);
        assert_eq!(std::mem::offset_of!(MaskParams, pad), 68);
        assert_eq!(std::mem::offset_of!(MaskParams, clip), 72);
        assert_eq!(std::mem::offset_of!(MaskParams, corners), 88);
        assert_eq!(std::mem::offset_of!(MaskParams, corner_smoothing), 104);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
            corner_smoothing: 34.0,
            pad: 0,
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
                34.0_f32.to_bits(),
                0,
            ]
        );
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../gpui/src/backdrop_test_fixture.rs"]
mod render_fixture;

#[cfg(all(test, target_os = "linux"))]
#[test]
fn render_fixture_cases() -> anyhow::Result<()> {
    use gpui::PlatformHeadlessRenderer as _;
    let mut renderer = crate::WgpuHeadlessRenderer::new()?;
    render_fixture::run("", &[], |scene, size| {
        renderer.render_scene_to_image(scene, size)
    })?;
    let mut renderer = crate::WgpuHeadlessRenderer::new_premultiplied()?;
    render_fixture::run(".premultiplied", &[], |scene, size| {
        renderer.render_scene_to_image(scene, size)
    })
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn collapsed_inset_shadow_hole_fills_element() -> anyhow::Result<()> {
    use gpui::{
        Bounds, ContentMask, Corners, DevicePixels, Hsla, PlatformHeadlessRenderer as _,
        ScaledPixels, Scene, Shadow, Size, point, size,
    };

    let mut renderer = crate::WgpuHeadlessRenderer::new()?;
    let viewport = Size::new(DevicePixels(64), DevicePixels(64));
    let full = Bounds::new(
        point(ScaledPixels(0.0), ScaledPixels(0.0)),
        size(ScaledPixels(64.0), ScaledPixels(64.0)),
    );
    let element = Bounds::new(
        point(ScaledPixels(8.0), ScaledPixels(8.0)),
        size(ScaledPixels(48.0), ScaledPixels(48.0)),
    );
    let collapsed_hole = Bounds::new(
        point(ScaledPixels(32.5), ScaledPixels(32.5)),
        size(ScaledPixels(0.0), ScaledPixels(0.0)),
    );
    for blur_radius in [8.0, 0.0] {
        let mut scene = Scene::default();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(blur_radius),
            bounds: element,
            content_mask: ContentMask { bounds: full },
            corner_radii: Corners::default(),
            color: Hsla {
                h: 0.0,
                s: 1.0,
                l: 0.5,
                a: 1.0,
            },
            shape_bounds: collapsed_hole,
            shape_corner_radii: Corners::default(),
            inset: true.into(),
            element_corner_smoothing: 0.0,
            element_bounds: element,
            element_corner_radii: Corners::default(),
        });
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        for (x, y) in [(32, 32), (20, 20), (44, 44)] {
            let pixel = image.get_pixel(x, y).0;
            assert_eq!(
                pixel,
                [255, 0, 0, 255],
                "collapsed inset shadow (blur={blur_radius}) at ({x},{y}) must fill element"
            );
        }
    }
    Ok(())
}
