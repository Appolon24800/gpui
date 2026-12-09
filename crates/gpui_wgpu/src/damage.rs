//! Damage tracking: which pixels of a frame can differ from the frame drawn before it.
//!
//! The renderer keeps the last frame it drew in a texture of its own. Each frame is compared with
//! the one before it, primitive by primitive, and only the area where they differ is drawn again,
//! into that texture, before it is copied to the window. A blur reads around every pixel it
//! writes, so the area grows by each blur's reach on its way out of a layer, and what a layer has
//! to hold grows by the same reach on its way in. A backdrop reads what lies under it, which the
//! kept frame no longer holds once the backdrop was drawn over it, so damage that reaches a
//! backdrop takes in the whole area the backdrop reads. Drawn this way, every pixel inside the
//! damage comes out as a full frame draws it, and every pixel outside it is the one the last frame
//! drew.

use std::{hash::Hasher, ops::Range};

use collections::{FxHashMap, FxHasher};
use gpui::{
    BlurPasses, Bounds, GAUSSIAN_REACH, LayerEffect, PrimitiveBatch, ScaledPixels, Scene, point,
    size,
};
use smallvec::SmallVec;

/// How many primitives the two frames may differ in, together, before the comparison gives up and
/// the frame is drawn whole. Matching them costs more than it can save past this.
const DIFF_LIMIT: usize = 120_000;

/// The share of the frame damage may cover before the frame is drawn whole. A frame drawn whole
/// clears its target rather than loading it, which a tiled GPU does for free.
const MOST_DAMAGE: f32 = 0.7;

/// How many frames in a row may be drawn whole before the renderer stops keeping a copy of the
/// frame, when nothing else needs one. Copying it to the window costs a pass over every pixel.
const WHOLE_STREAK: u32 = 4;

/// A rectangle of whole device pixels in frame coordinates, from `left` and `top` up to but not
/// including `right` and `bottom`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub const EMPTY: Self = Self {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    /// The whole of a frame of `size`.
    pub fn frame(size: (u32, u32)) -> Self {
        Self {
            left: 0,
            top: 0,
            right: size.0 as i32,
            bottom: size.1 as i32,
        }
    }

    /// Every pixel `bounds` touches.
    pub fn covering(bounds: Bounds<ScaledPixels>) -> Self {
        let left = bounds.origin.x.0;
        let top = bounds.origin.y.0;
        let right = left + bounds.size.width.0;
        let bottom = top + bounds.size.height.0;
        // Written this way round, NaN bounds come out empty too.
        if !(right > left && bottom > top) {
            return Self::EMPTY;
        }
        let whole = |value: f32| value.clamp(-16_777_216., 16_777_216.) as i32;
        Self {
            left: whole(left.floor()),
            top: whole(top.floor()),
            right: whole(right.ceil()),
            bottom: whole(bottom.ceil()),
        }
        .normalized()
    }

    fn normalized(self) -> Self {
        match self.is_empty() {
            true => Self::EMPTY,
            false => self,
        }
    }

    pub fn is_empty(self) -> bool {
        self.right <= self.left || self.bottom <= self.top
    }

    pub fn union(self, other: Self) -> Self {
        match (self.is_empty(), other.is_empty()) {
            (true, _) => other,
            (_, true) => self,
            _ => Self {
                left: self.left.min(other.left),
                top: self.top.min(other.top),
                right: self.right.max(other.right),
                bottom: self.bottom.max(other.bottom),
            },
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        }
        .normalized()
    }

    pub fn intersects(self, other: Self) -> bool {
        !self.intersect(other).is_empty()
    }

    pub fn contains(self, other: Self) -> bool {
        other.is_empty()
            || (self.left <= other.left
                && self.top <= other.top
                && self.right >= other.right
                && self.bottom >= other.bottom)
    }

    /// The rectangle grown by `by` pixels on every side.
    pub fn dilate(self, by: i32) -> Self {
        match self.is_empty() {
            true => self,
            false => Self {
                left: self.left.saturating_sub(by),
                top: self.top.saturating_sub(by),
                right: self.right.saturating_add(by),
                bottom: self.bottom.saturating_add(by),
            },
        }
    }

    pub fn area(self) -> u64 {
        match self.is_empty() {
            true => 0,
            false => (self.right - self.left) as u64 * (self.bottom - self.top) as u64,
        }
    }

    pub fn bounds(self) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(
                ScaledPixels(self.left as f32),
                ScaledPixels(self.top as f32),
            ),
            size(
                ScaledPixels((self.right - self.left) as f32),
                ScaledPixels((self.bottom - self.top) as f32),
            ),
        )
    }

    /// The rectangle as a scissor, `[x, y, width, height]`. It must lie within the target.
    pub fn scissor(self) -> [u32; 4] {
        [
            self.left.max(0) as u32,
            self.top.max(0) as u32,
            (self.right - self.left).max(0) as u32,
            (self.bottom - self.top).max(0) as u32,
        ]
    }
}

/// How the frame loop groups neighbouring layers that share one target and one blur: for each
/// batch, whether the layer it opens joins the one already open, and for each layer, the first
/// layer of its group. The frame loop follows `merges`, so the decision is made only here.
pub(crate) struct Groups {
    pub merges: Vec<bool>,
    pub of: Vec<usize>,
}

/// Groups the frame's layers the way its loop opens them. `chains` holds each batch's layers,
/// outermost first; `hit` marks layers composited from the cache, which are never opened;
/// `prerendered` marks layers drawn ahead of the frame, whose batches close every open layer;
/// `unmergeable` marks layers that must keep a target of their own.
pub(crate) fn groups<'a>(
    scene: &Scene,
    chains: impl Iterator<Item = &'a [usize]>,
    hit: &[bool],
    prerendered: &[bool],
    unmergeable: &[bool],
    depth_limit: usize,
) -> Groups {
    let mut of: Vec<usize> = (0..scene.effects.len()).collect();
    let mut merges = Vec::new();
    let mut stack: SmallVec<[usize; 8]> = SmallVec::new();
    for chain in chains {
        if chain.first().is_some_and(|root| prerendered[*root]) {
            stack.clear();
            merges.push(false);
            continue;
        }
        let mut wanted: SmallVec<[usize; 8]> = chain.iter().copied().collect();
        if wanted.last().is_some_and(|index| hit[*index]) {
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
                let open = stack[shared];
                let next = wanted[shared];
                if scene.effects[open].can_merge_with(&scene.effects[next])
                    && !unmergeable[open]
                    && !unmergeable[next]
                {
                    of[next] = of[open];
                    stack[shared] = next;
                    merged = true;
                    break;
                }
            }
            stack.pop();
        }
        merges.push(merged);
        for index in wanted.iter().skip(shared + usize::from(merged)) {
            if stack.len() >= depth_limit {
                break;
            }
            stack.push(*index);
        }
    }
    Groups { merges, of }
}

/// What damage tracking knows about one filtered layer of the frame.
#[derive(Clone, Copy)]
pub(crate) struct Layer {
    /// The pixels the layer can paint into whatever it is drawn into: the area it is composited
    /// through, shared with the layers it is merged with.
    out: Rect,
    /// How far a pixel the layer holds can spread on its way out, through its blur.
    reach: i32,
    /// Whether the layer is scaled or moved on its way out, which puts its contents elsewhere.
    transforms: bool,
    /// Whether the layer is drawn whole whatever the damage, as one the blur cache fills is.
    whole: bool,
    parent: Option<usize>,
    /// The layer, the layers around it and those it is merged with, as one hash. The same
    /// primitive in a layer whose context changed can paint other pixels.
    context: u64,
}

/// Describes the frame's layers for damage tracking. `group` is [`Groups::of`], `whole` marks
/// layers drawn whole and `prerendered` the layers drawn ahead of the frame.
pub(crate) fn layers(
    scene: &Scene,
    group: &[usize],
    whole: &[bool],
    prerendered: &[bool],
) -> Vec<Layer> {
    let effects = &scene.effects;
    let own: Vec<u64> = effects.iter().map(effect_hash).collect();
    let mut spans: FxHashMap<usize, (Rect, FxHasher)> = FxHashMap::default();
    for (index, effect) in effects.iter().enumerate() {
        let (span, signature) = spans
            .entry(group[index])
            .or_insert_with(|| (Rect::EMPTY, FxHasher::default()));
        *span = span.union(Rect::covering(
            effect.destination_scissor_bounds(effect.destination_clip()),
        ));
        signature.write_u64(own[index]);
    }
    let mut layers: Vec<Layer> = Vec::with_capacity(effects.len());
    for (index, effect) in effects.iter().enumerate() {
        let (span, signature) = &spans[&group[index]];
        let mut context = FxHasher::default();
        if let Some(parent) = effect.parent {
            context.write_u64(layers[parent].context);
        }
        context.write_u64(own[index]);
        context.write_u64(signature.finish());
        context.write_u8(prerendered[index] as u8);
        let reach = match effect.filter.blurs() {
            true => blur_reach(effect.filter.blur) + 1,
            false => 1,
        };
        layers.push(Layer {
            out: *span,
            reach,
            transforms: effect.filter.transforms(),
            whole: whole[index],
            parent: effect.parent,
            context: context.finish(),
        });
    }
    layers
}

/// What a frame has to draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Damage {
    /// Every pixel, into a cleared target.
    Whole,
    /// The pixels in this rectangle, over the kept copy of the last frame.
    Partial(Rect),
    /// Nothing: the kept copy of the last frame is this frame.
    Unchanged,
}

/// How a frame is drawn, decided before any of it is.
pub(crate) struct Plan {
    pub damage: Damage,
    /// Whether the frame is drawn into the kept copy, which is copied to the window after.
    pub keep: bool,
    /// What each layer's target has to hold, by layer: `None` for all of it.
    pub need: Vec<Option<Rect>>,
    /// The layers nothing in the damage comes from, which are not drawn at all.
    pub skip: Vec<bool>,
    /// The pixels each batch draws into, in the coordinates of the target it is drawn in.
    pub batches: Vec<Rect>,
}

impl Plan {
    /// A frame drawn whole straight into its target, for a renderer that does not track damage.
    pub fn whole(layers: usize) -> Self {
        Self {
            damage: Damage::Whole,
            keep: false,
            need: vec![None; layers],
            skip: vec![false; layers],
            batches: Vec::new(),
        }
    }

    /// What a target holding `layer`, or the frame for `None`, has to hold.
    pub fn need_of(&self, layer: Option<usize>) -> Option<Rect> {
        match (layer, self.damage) {
            (Some(layer), _) => self.need[layer],
            (None, Damage::Partial(rect)) => Some(rect),
            (None, _) => None,
        }
    }

    /// Whether `batch` draws anything a target that has to hold `need` keeps.
    pub fn draws(&self, batch: usize, need: Option<Rect>) -> bool {
        match need {
            Some(need) => self
                .batches
                .get(batch)
                .is_none_or(|rect| rect.intersects(need)),
            None => true,
        }
    }
}

/// One primitive as damage tracking remembers it.
#[derive(Clone, Copy)]
struct Entry {
    hash: u64,
    context: u64,
    bytes: (u32, u32),
    /// The pixels of the frame the primitive can change.
    out: Rect,
    /// The pixels it can change in the frame and in the target of every layer around it, before
    /// each composite clips them, which a backdrop in one of those layers reads.
    touched: Rect,
}

/// What a frame drew, for the next frame to compare itself with.
#[derive(Default)]
struct Snapshot {
    entries: Vec<Entry>,
    bytes: Vec<u8>,
    frame: (u32, u32),
    removals: u64,
    /// Whether the frame drew anything from outside the scene, a surface or a native view.
    foreign: bool,
}

impl Snapshot {
    fn clear(&mut self) {
        self.entries.clear();
        self.bytes.clear();
        self.foreign = false;
    }

    fn bytes(&self, entry: &Entry) -> &[u8] {
        &self.bytes[entry.bytes.0 as usize..entry.bytes.1 as usize]
    }

    /// Records one primitive from its plain bytes past its draw order.
    fn push(&mut self, kind: u8, context: u64, bytes: &[u8], (out, touched): (Rect, Rect)) {
        let start = self.bytes.len() as u32;
        self.bytes.extend_from_slice(bytes);
        let mut hasher = FxHasher::default();
        hasher.write_u8(kind);
        hasher.write(bytes);
        self.entries.push(Entry {
            hash: hasher.finish(),
            context,
            bytes: (start, self.bytes.len() as u32),
            out,
            touched,
        });
    }
}

/// A backdrop of the frame, what it reads and what it changes.
struct Footprint {
    /// What the backdrop reads under itself.
    reads: Rect,
    /// The pixels of the frame what it draws can change, through the blurs of the layers around
    /// it. A change under it changes what it draws, which those blurs spread past what it reads.
    changes: Rect,
    /// The pixels it can change in the frame and in the targets of the layers around it.
    touched: Rect,
    /// How far damage can reach towards it before it reaches what it draws, through the blurs of
    /// the layers around it.
    reach: i32,
    /// Whether a layer around it is transformed, which puts what it reads elsewhere.
    transformed: bool,
}

/// Compares each frame with the one before it.
#[derive(Default)]
pub(crate) struct Tracker {
    previous: Snapshot,
    current: Snapshot,
    /// Whether the kept copy of the frame holds what `previous` drew.
    held: bool,
    /// Frames drawn whole in a row.
    streak: u32,
    /// What the last frame planned drew.
    last: Option<Damage>,
}

impl Tracker {
    /// Forgets the kept copy of the frame, so the next frame is drawn whole.
    pub fn invalidate(&mut self) {
        self.held = false;
    }

    /// What the last frame planned drew.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn last(&self) -> Option<Damage> {
        self.last
    }

    /// Plans a frame. `batches` holds each batch and its layers, `layers` comes from [`layers`],
    /// `removals` from the atlas. `mirrored` says whether the frame goes through a texture
    /// anyway, which makes keeping it free.
    #[allow(clippy::too_many_arguments)]
    pub fn plan<'a>(
        &mut self,
        scene: &Scene,
        batches: impl Iterator<Item = (&'a PrimitiveBatch, &'a [usize])>,
        layers: &[Layer],
        frame: (u32, u32),
        removals: u64,
        mirrored: bool,
    ) -> Plan {
        let frame_rect = Rect::frame(frame);
        self.current.clear();
        self.current.frame = frame;
        self.current.removals = removals;
        self.current.foreign = !scene.surfaces.is_empty() || !scene.native_views.is_empty();

        let mut rects = Vec::new();
        let mut footprints = Vec::new();
        for (batch, chain) in batches {
            let context = chain.last().map_or(0, |index| layers[*index].context);
            let reach = |rect: Rect| {
                let (out, touched) = out_of(rect, chain, layers);
                (out.intersect(frame_rect), touched.intersect(frame_rect))
            };
            let mut drawn = Rect::EMPTY;
            let mut record = |kind: u8, context: u64, bytes: &[u8], clipped: Rect| {
                let rect = clipped.dilate(1);
                drawn = drawn.union(rect);
                self.current.push(kind, context, bytes, reach(rect));
            };
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    for shadow in &scene.shadows[range.clone()] {
                        let clipped = shadow.bounds.intersect(&shadow.content_mask.bounds);
                        record(0, context, plain(shadow, 4), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::Backdrops(range) => {
                    let backdrops = &scene.backdrops[range.clone()];
                    // Every backdrop of a batch blurs as far as its widest, so that is part of
                    // what each one draws.
                    let sigma = backdrops
                        .iter()
                        .fold(0., |widest: f32, backdrop| widest.max(backdrop.blur));
                    let mut hasher = FxHasher::default();
                    hasher.write_u64(context);
                    hasher.write_u32(sigma.to_bits());
                    let blurred = hasher.finish();
                    let margin = blur_reach(sigma) + 1;
                    let around: i32 = chain.iter().map(|index| layers[*index].reach).sum();
                    let transformed = chain.iter().any(|index| layers[*index].transforms);
                    for backdrop in backdrops {
                        let clipped = Rect::covering(
                            backdrop.bounds.intersect(&backdrop.content_mask.bounds),
                        );
                        record(1, blurred, plain(backdrop, 4), clipped);
                        let (changes, touched) = reach(clipped.dilate(1));
                        footprints.push(Footprint {
                            reads: clipped.dilate(margin).intersect(frame_rect),
                            changes,
                            touched,
                            reach: around,
                            transformed,
                        });
                    }
                }
                PrimitiveBatch::Quads(range) => {
                    for quad in &scene.quads[range.clone()] {
                        let clipped = quad.bounds.intersect(&quad.content_mask.bounds);
                        record(2, context, plain(quad, 4), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::Shaders { range, .. } => {
                    for shader in &scene.shaders[range.clone()] {
                        let clipped = shader.bounds.intersect(&shader.content_mask.bounds);
                        record(3, context, plain(shader, 4), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::Paths(range) => {
                    for path in &scene.paths[range.clone()] {
                        let (paint, tiles, curves) = path.drawing();
                        let bounds = path.painted_bounds();
                        let clipped = bounds.intersect(&paint.content_mask.bounds);
                        let mut bytes = Vec::with_capacity(
                            std::mem::size_of_val(&bounds)
                                + std::mem::size_of_val(paint)
                                + std::mem::size_of_val(tiles)
                                + std::mem::size_of_val(curves),
                        );
                        bytes.extend_from_slice(plain(&bounds, 0));
                        bytes.extend_from_slice(plain(paint, 0));
                        bytes.extend_from_slice(plain_slice(tiles));
                        bytes.extend_from_slice(plain_slice(curves));
                        record(4, context, &bytes, Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    for underline in &scene.underlines[range.clone()] {
                        let clipped = underline.bounds.intersect(&underline.content_mask.bounds);
                        record(5, context, plain(underline, 4), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    for sprite in &scene.monochrome_sprites[range.clone()] {
                        let clipped = sprite
                            .transformation
                            .transform_bounds(sprite.bounds)
                            .intersect(&sprite.content_mask.bounds);
                        // The animation id after the order names an entry of the scene, not
                        // anything drawn; the pose it sets is in the transformation and colour.
                        record(6, context, plain(sprite, 8), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    for sprite in &scene.subpixel_sprites[range.clone()] {
                        let clipped = sprite
                            .transformation
                            .transform_bounds(sprite.bounds)
                            .intersect(&sprite.content_mask.bounds);
                        record(7, context, plain(sprite, 4), Rect::covering(clipped));
                    }
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    for sprite in &scene.polychrome_sprites[range.clone()] {
                        let clipped = sprite.bounds.intersect(&sprite.content_mask.bounds);
                        record(8, context, plain(sprite, 4), Rect::covering(clipped));
                    }
                }
                // Surfaces and native views draw what the scene does not hold, so a frame with
                // one is drawn whole.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
            rects.push(drawn);
        }

        let comparable = self.previous.frame == frame
            && self.previous.removals == removals
            && !self.previous.foreign
            && !self.current.foreign;
        let changed = comparable
            .then(|| diff(&self.previous, &self.current))
            .flatten()
            .and_then(|(out, touched)| close_over_backdrops(out, touched, &footprints))
            .map(|rect| rect.intersect(frame_rect));
        let most = (frame_rect.area() as f32 * MOST_DAMAGE) as u64;
        let small = changed.is_some_and(|rect| rect.area() <= most);

        // The kept copy is drawn into when it already holds the last frame, and otherwise once
        // the damage is small or the frame goes through a texture anyway, so the next frame can
        // draw only its damage. A run of frames drawn whole with nothing else needing the copy
        // stops keeping it until the damage is small again.
        let keep = match self.held {
            true => mirrored || small || self.streak < WHOLE_STREAK,
            false => mirrored || small,
        };
        let damage = match (self.held && keep, changed) {
            (true, Some(rect)) if rect.is_empty() => Damage::Unchanged,
            (true, Some(rect)) if small => Damage::Partial(rect),
            _ => Damage::Whole,
        };
        self.last = Some(damage);
        self.streak = match damage {
            Damage::Whole => self.streak.saturating_add(1),
            _ => 0,
        };

        let mut need = vec![None; layers.len()];
        let mut skip = vec![false; layers.len()];
        if let Damage::Partial(rect) = damage {
            for (index, layer) in layers.iter().enumerate() {
                let (outer, skipped) = match layer.parent {
                    Some(parent) => (need[parent], skip[parent]),
                    None => (Some(rect), false),
                };
                skip[index] = skipped || outer.is_some_and(|outer| !layer.out.intersects(outer));
                need[index] = match (outer, layer.transforms || layer.whole) {
                    (Some(outer), false) => Some(outer.dilate(layer.reach).intersect(frame_rect)),
                    _ => None,
                };
            }
        }
        Plan {
            damage,
            keep,
            need,
            skip,
            batches: rects,
        }
    }

    /// Takes the frame just planned as the one the next frame compares with. `kept` says whether
    /// it was drawn into the kept copy.
    pub fn commit(&mut self, kept: bool) {
        std::mem::swap(&mut self.previous, &mut self.current);
        self.held = kept;
    }
}

/// The pixels of the frame a change inside `chain`'s innermost layer, over `rect` of it, can
/// reach: each layer on the way out spreads it by its blur and clips it to what it composites,
/// and a transformed one can put it anywhere it lands. Also returns those pixels together with
/// the ones it reaches in the target of every layer on the way.
fn out_of(mut rect: Rect, chain: &[usize], layers: &[Layer]) -> (Rect, Rect) {
    let mut touched = rect;
    for index in chain.iter().rev() {
        if rect.is_empty() {
            break;
        }
        let layer = &layers[*index];
        rect = match layer.transforms {
            true => layer.out,
            false => rect.dilate(layer.reach).intersect(layer.out),
        };
        touched = touched.union(rect);
    }
    (rect, touched)
}

/// Grows `damage` over everything the backdrops it reaches read and change, until it reaches no
/// more, or `None` when it reaches one that reads through a transformed layer. `touched` is
/// everything that changed in the frame and in the layer targets, which a backdrop in one of
/// those layers reads before its layer's composite clips it.
fn close_over_backdrops(
    mut damage: Rect,
    mut touched: Rect,
    footprints: &[Footprint],
) -> Option<Rect> {
    if touched.is_empty() {
        return Some(damage);
    }
    loop {
        let mut grew = false;
        for footprint in footprints {
            // A backdrop is drawn again when what it reads changed, or when the damage it draws
            // into reaches it through the blurs around it.
            let read = touched.intersects(footprint.reads);
            if !read && !damage.intersects(footprint.reads.dilate(footprint.reach)) {
                continue;
            }
            if footprint.transformed {
                return None;
            }
            let reached = footprint.reads.union(footprint.changes);
            if !damage.contains(reached) || !touched.contains(footprint.touched) {
                damage = damage.union(reached);
                touched = touched.union(reached).union(footprint.touched);
                grew = true;
            }
        }
        if !grew {
            return Some(damage);
        }
    }
}

/// The pixels where two frames differ and those where their layer targets do, or `None` when
/// they differ too much to tell.
///
/// The frames are lists of primitives in drawing order. Those both share at either end are left
/// out, and the rest are matched up, each primitive with the first one of the other frame it is
/// identical to. The longest run of matches that keeps its order in both frames is what both
/// draw alike: any pixel no other primitive covers sees the same primitives in the same order.
/// Everything else changed, and every pixel it covers in either frame is damaged.
fn diff(previous: &Snapshot, current: &Snapshot) -> Option<(Rect, Rect)> {
    let (old, new) = (&previous.entries, &current.entries);
    let same = |a: &Entry, b: &Entry| {
        a.hash == b.hash && a.context == b.context && previous.bytes(a) == current.bytes(b)
    };
    let mut start = 0;
    while start < old.len() && start < new.len() && same(&old[start], &new[start]) {
        start += 1;
    }
    let mut end = 0;
    while end < old.len() - start
        && end < new.len() - start
        && same(&old[old.len() - 1 - end], &new[new.len() - 1 - end])
    {
        end += 1;
    }
    let old_middle: Range<usize> = start..old.len() - end;
    let new_middle: Range<usize> = start..new.len() - end;
    if old_middle.len() + new_middle.len() > DIFF_LIMIT {
        return None;
    }

    // Each list holds the old primitives with one hash, last first, so the first one comes off
    // the end.
    let mut by_hash: FxHashMap<u64, SmallVec<[u32; 2]>> = FxHashMap::default();
    for index in old_middle.clone().rev() {
        by_hash
            .entry(old[index].hash)
            .or_default()
            .push(index as u32);
    }
    let mut matches: Vec<(u32, u32)> = Vec::new();
    for index in new_middle.clone() {
        let Some(candidates) = by_hash.get_mut(&new[index].hash) else {
            continue;
        };
        if let Some(at) = candidates
            .iter()
            .rposition(|old_index| same(&old[*old_index as usize], &new[index]))
        {
            matches.push((index as u32, candidates.remove(at)));
        }
    }

    // The longest run of matches whose old indices rise, by patience sorting.
    let mut tails: Vec<usize> = Vec::new();
    let mut before = vec![usize::MAX; matches.len()];
    for (at, (_, old_index)) in matches.iter().enumerate() {
        let place = tails.partition_point(|tail| matches[*tail].1 < *old_index);
        if place > 0 {
            before[at] = tails[place - 1];
        }
        match place == tails.len() {
            true => tails.push(at),
            false => tails[place] = at,
        }
    }
    let mut old_kept = vec![false; old_middle.len()];
    let mut new_kept = vec![false; new_middle.len()];
    let mut walk = tails.last().copied();
    while let Some(at) = walk {
        let (new_index, old_index) = matches[at];
        new_kept[new_index as usize - start] = true;
        old_kept[old_index as usize - start] = true;
        walk = (before[at] != usize::MAX).then_some(before[at]);
    }

    let (mut damage, mut touched) = (Rect::EMPTY, Rect::EMPTY);
    let changed = old[old_middle]
        .iter()
        .zip(&old_kept)
        .chain(new[new_middle].iter().zip(&new_kept))
        .filter(|(_, kept)| !**kept);
    for (entry, _) in changed {
        damage = damage.union(entry.out);
        touched = touched.union(entry.touched);
    }
    Some((damage, touched))
}

/// How far, in pixels of the frame and along either axis, what a blur of `sigma` writes at a pixel
/// depends on what it reads.
///
/// A gaussian reads its reach and one texel more for its paired bilinear taps. A pyramid's pass
/// down into a level reads one texel of the level above past the texels under it, the gaussian at
/// the deepest level reads its spread of that level's texels, each pass up reads up to three
/// texels of the level it grows into past the one it writes, and the composite reads the pixel
/// itself. Every pass writes more than this around its clip, see [`gpui::Pyramid`], but what it
/// writes past this never reaches a pixel inside the clip.
fn blur_reach(sigma: f32) -> i32 {
    match BlurPasses::for_sigma(sigma) {
        BlurPasses::Gaussian(sigma) => (sigma * GAUSSIAN_REACH).ceil() as i32 + 1,
        BlurPasses::Pyramid(pyramid) => {
            let deepest = 1i32 << pyramid.levels;
            let spread = (pyramid.sigma * GAUSSIAN_REACH).ceil() as i32 + 1;
            // down: deepest - 1, gaussian: spread * deepest, up: 3 * (deepest - 1), with a
            // texel of the deepest level and two pixels to spare
            deepest * (spread + 6) - 2
        }
    }
}

/// Hashes what a layer does to its contents and where, leaving out its orders and its parent's
/// index, which another frame can hand out differently for the same layer.
fn effect_hash(effect: &LayerEffect) -> u64 {
    let mut hasher = FxHasher::default();
    let bounds = |hasher: &mut FxHasher, bounds: Bounds<ScaledPixels>| {
        for edge in [
            bounds.origin.x.0,
            bounds.origin.y.0,
            bounds.size.width.0,
            bounds.size.height.0,
        ] {
            hasher.write_u32(edge.to_bits());
        }
    };
    bounds(&mut hasher, effect.source_bounds);
    bounds(&mut hasher, effect.destination_bounds);
    bounds(&mut hasher, effect.content_mask);
    hasher.write_u32(effect.transform_origin.x.0.to_bits());
    hasher.write_u32(effect.transform_origin.y.0.to_bits());
    let filter = &effect.filter;
    for value in [
        filter.blur,
        filter.fade_top,
        filter.fade_bottom,
        filter.fade_left,
        filter.fade_right,
        filter.scale,
        filter.translate.x.0,
        filter.translate.y.0,
        filter.corners.top_left.0,
        filter.corners.top_right.0,
        filter.corners.bottom_right.0,
        filter.corners.bottom_left.0,
        filter.corner_smoothing,
        filter.opacity,
    ] {
        hasher.write_u32(value.to_bits());
    }
    bounds(&mut hasher, filter.clip);
    hasher.finish()
}

/// The bytes of a primitive past its first `skip`, which hold its draw order.
fn plain<T: Copy>(value: &T, skip: usize) -> &[u8] {
    // SAFETY: primitives are `repr(C)` plain data the renderer uploads byte for byte.
    let bytes = unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    };
    &bytes[skip..]
}

fn plain_slice<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: as for `plain`.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::WgpuHeadlessRenderer;
    use gpui::{
        Backdrop, Background, BorderStyle, ContentMask, Corners, DevicePixels, Edges, Filter, Hsla,
        PaintedPath, PathBuilder, PlatformHeadlessRenderer as _, Quad, Shadow, px,
    };

    /// The side of every test frame, in device pixels.
    const SIDE: f32 = 160.;

    /// A small deterministic random source, so a failure replays from its seed.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        fn chance(&mut self, odds: f32) -> bool {
            self.unit() < odds
        }

        fn between(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * self.unit()
        }

        /// A position on the frame, often a fractional one, as layout hands out.
        fn place(&mut self) -> f32 {
            let at = self.between(-8., SIDE);
            match self.chance(0.5) {
                true => at.round(),
                false => at,
            }
        }

        fn rect(&mut self) -> Bounds<ScaledPixels> {
            let (x, y) = (self.place(), self.place());
            let (width, height) = (self.between(2., 40.), self.between(2., 40.));
            Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(width), ScaledPixels(height)),
            )
        }

        fn color(&mut self) -> Hsla {
            Hsla {
                h: self.unit(),
                s: self.between(0.3, 1.),
                l: self.between(0.2, 0.8),
                a: match self.chance(0.5) {
                    true => 1.,
                    false => self.between(0.2, 1.),
                },
            }
        }

        fn filter(&mut self) -> Filter {
            let mut filter = Filter::default();
            match self.below(6) {
                0 => filter.blur = self.between(0.5, 4.),
                1 => filter.blur = self.between(4.5, wide_blur()),
                2 => {
                    filter.fade_top = self.between(0., 12.);
                    filter.fade_bottom = self.between(0., 12.);
                }
                3 => filter.opacity = self.between(0.2, 0.9),
                4 => {
                    filter.scale = self.between(0.5, 1.3);
                    filter.translate = point(
                        ScaledPixels(self.between(-6., 6.)),
                        ScaledPixels(self.between(-6., 6.)),
                    );
                }
                _ => {
                    filter.blur = self.between(1., 12.);
                    filter.opacity = self.between(0.4, 1.);
                }
            }
            filter
        }
    }

    /// The widest layer blur the runs draw, `GPUI_DAMAGE_TEST_BLUR` or 20.
    fn wide_blur() -> f32 {
        std::env::var("GPUI_DAMAGE_TEST_BLUR")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(20.)
    }

    /// One thing a test frame paints.
    #[derive(Clone, Debug)]
    enum Item {
        Quad(Bounds<ScaledPixels>, Hsla, f32),
        Shadow(Bounds<ScaledPixels>, f32, Hsla),
        Path(Bounds<ScaledPixels>, Hsla),
        Backdrop(Bounds<ScaledPixels>, f32),
        Layer(Bounds<ScaledPixels>, Filter, Vec<Item>),
    }

    fn item(random: &mut Random, depth: usize) -> Item {
        match random.below(match depth < 2 {
            true => 10,
            false => 7,
        }) {
            0..=3 => Item::Quad(random.rect(), random.color(), random.between(0., 6.)),
            4 => Item::Shadow(random.rect(), random.between(0., 6.), random.color()),
            5 => Item::Path(random.rect(), random.color()),
            6 => Item::Backdrop(random.rect(), random.between(0.5, wide_blur() - 8.)),
            _ => Item::Layer(
                random.rect(),
                random.filter(),
                (0..1 + random.below(4))
                    .map(|_| item(random, depth + 1))
                    .collect(),
            ),
        }
    }

    /// A run of items to start from, with some neighbouring layers sharing a filter.
    fn items(random: &mut Random) -> Vec<Item> {
        let mut items: Vec<Item> = (0..2 + random.below(10)).map(|_| item(random, 0)).collect();
        for at in 1..items.len() {
            if random.chance(0.3)
                && let (Item::Layer(_, filter, _), Item::Layer(_, next, _)) =
                    (items[at - 1].clone(), &mut items[at])
            {
                *next = filter;
            }
        }
        items
    }

    /// Changes one thing about one item, the way a frame of an app does.
    fn mutate(random: &mut Random, items: &mut Vec<Item>) {
        if items.is_empty() || random.chance(0.1) {
            let at = random.below(items.len() as u64 + 1) as usize;
            items.insert(at, item(random, 1));
            return;
        }
        let at = random.below(items.len() as u64) as usize;
        if random.chance(0.08) {
            items.remove(at);
            return;
        }
        let nudge = |random: &mut Random, bounds: &mut Bounds<ScaledPixels>| match random.below(3) {
            0 => bounds.origin.x.0 += random.between(-4., 4.).round(),
            1 => bounds.origin.y.0 += random.between(-4., 4.),
            _ => bounds.size.width.0 = (bounds.size.width.0 + random.between(-3., 3.)).max(1.),
        };
        match &mut items[at] {
            Item::Quad(bounds, color, _)
            | Item::Shadow(bounds, _, color)
            | Item::Path(bounds, color) => match random.chance(0.5) {
                true => *color = random.color(),
                false => nudge(random, bounds),
            },
            Item::Backdrop(bounds, blur) => match random.chance(0.5) {
                true => *blur = random.between(0.5, 16.),
                false => nudge(random, bounds),
            },
            Item::Layer(bounds, filter, children) => match random.below(4) {
                0 => *filter = random.filter(),
                1 => nudge(random, bounds),
                _ => mutate(random, children),
            },
        }
        // Neighbouring layers with the same filter share a target, which a frame can make and
        // break.
        if items.len() > 1 && random.chance(0.15) {
            let at = random.below(items.len() as u64 - 1) as usize;
            if let (Item::Layer(_, filter, _), Item::Layer(_, next, _)) =
                (items[at].clone(), &mut items[at + 1])
            {
                *next = filter;
            }
        }
        // Swapping two neighbours changes which draws over the other.
        if items.len() > 1 && random.chance(0.1) {
            let at = random.below(items.len() as u64 - 1) as usize;
            items.swap(at, at + 1);
        }
    }

    fn frame_bounds() -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(SIDE), ScaledPixels(SIDE)),
        )
    }

    fn paint(scene: &mut Scene, items: &[Item]) {
        let mask = ContentMask {
            bounds: frame_bounds(),
        };
        for item in items {
            match item {
                Item::Quad(bounds, color, radius) => scene.insert_primitive(Quad {
                    order: 0,
                    border_style: BorderStyle::Solid,
                    bounds: *bounds,
                    content_mask: mask,
                    background: (*color).into(),
                    border_color: *color,
                    corner_radii: Corners::all(ScaledPixels(*radius)),
                    border_widths: Edges::default(),
                    corner_smoothing: 0.,
                    pad: 0,
                }),
                Item::Shadow(bounds, blur, color) => scene.insert_primitive(Shadow {
                    order: 0,
                    blur_radius: ScaledPixels(*blur),
                    bounds: bounds.dilate(ScaledPixels(blur * 3. + 1.)),
                    corner_radii: Corners::default(),
                    content_mask: mask,
                    color: *color,
                    shape_bounds: *bounds,
                    shape_corner_radii: Corners::default(),
                    inset: false.into(),
                    element_corner_smoothing: 0.,
                    element_bounds: *bounds,
                    element_corner_radii: Corners::default(),
                }),
                Item::Path(bounds, color) => {
                    let mut builder = PathBuilder::fill();
                    let (x, y) = (bounds.origin.x.0, bounds.origin.y.0);
                    let (width, height) = (bounds.size.width.0, bounds.size.height.0);
                    builder.move_to(point(px(x), px(y)));
                    builder.line_to(point(px(x + width), px(y + height * 0.3)));
                    builder.line_to(point(px(x + width * 0.2), px(y + height)));
                    builder.close();
                    let path = builder.build().expect("a triangle builds");
                    let frame = Bounds::new(point(px(0.), px(0.)), size(px(SIDE), px(SIDE)));
                    scene.insert_primitive(PaintedPath::new(
                        path,
                        1.,
                        ContentMask { bounds: frame },
                        Background::from(*color),
                    ));
                }
                Item::Backdrop(bounds, blur) => scene.insert_primitive(Backdrop {
                    blur: *blur,
                    opacity: 1.,
                    bounds: *bounds,
                    content_mask: mask,
                    ..Backdrop::default()
                }),
                Item::Layer(bounds, filter, children) => {
                    let source = bounds.dilate(ScaledPixels(filter.blur * 3. + 1.));
                    scene.push_filter(source, source.center(), frame_bounds(), *filter);
                    paint(scene, children);
                    scene.pop_filter();
                }
            }
        }
    }

    fn scene(items: &[Item]) -> Scene {
        let mut scene = Scene::default();
        let white = Hsla {
            h: 0.,
            s: 0.,
            l: 1.,
            a: 1.,
        };
        paint(&mut scene, &[Item::Quad(frame_bounds(), white, 0.)]);
        paint(&mut scene, items);
        scene.finish();
        scene
    }

    /// Draws runs of frames that each change a little from the last, over the kept copy of the
    /// frame before, and checks every one against the same frame drawn whole.
    #[test]
    fn damaged_frames_match_whole_frames() -> anyhow::Result<()> {
        let frame = gpui::size(DevicePixels(SIDE as i32), DevicePixels(SIDE as i32));
        let mut tracked = WgpuHeadlessRenderer::tracking_damage()?;
        let mut whole = WgpuHeadlessRenderer::new()?;
        let (mut partial, mut unchanged, mut drawn) = (0, 0, 0);
        let seeds = std::env::var("GPUI_DAMAGE_TEST_SEEDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(40u64);
        for seed in 1..=seeds {
            let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut items = items(&mut random);
            for step in 0..60 {
                match random.chance(0.05) {
                    true => {}
                    false => mutate(&mut random, &mut items),
                }
                let scene = scene(&items);
                let image = tracked.render_scene_to_image(&scene, frame)?;
                let expected = whole.render_scene_to_image(&scene, frame)?;
                match tracked.last_damage() {
                    Some(Damage::Partial(_)) => partial += 1,
                    Some(Damage::Unchanged) => unchanged += 1,
                    _ => {}
                }
                drawn += 1;
                if let Some((x, y, got, want)) = image
                    .enumerate_pixels()
                    .zip(expected.pixels())
                    .find(|((_, _, got), want)| got != want)
                    .map(|((x, y, got), want)| (x, y, got.0, want.0))
                {
                    anyhow::bail!(
                        "seed {seed}, step {step}, damage {:?}: pixel ({x}, {y}) is {got:?} where \
                         a whole frame draws {want:?}",
                        tracked.last_damage()
                    );
                }
            }
        }
        // The runs are only a test of anything if many of their frames drew just their damage.
        eprintln!("{partial} of {drawn} frames drew their damage alone, {unchanged} none");
        anyhow::ensure!(
            partial * 2 > drawn,
            "only {partial} of {drawn} frames drew their damage alone"
        );
        anyhow::ensure!(unchanged > 0, "no frame was left unchanged");
        Ok(())
    }
}
