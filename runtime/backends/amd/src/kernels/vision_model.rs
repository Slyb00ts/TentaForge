// =============================================================================
// File: vision_model.rs
// Description: The vision towers as resident models of the plugin's load road (ADR-0065 S3): the cut that takes a tower's weights as they arrive (the `qwen3vl-vision-tower` profile's BF16 planes staged for the seal to convert, NemoChonk Nano's placed on the card as they are stored), and the per-seat image-row regions group 32's words fill (several windows appended while none is consumed) and release.
// Example: let mut cut = VisionCut::new(&context, &metadata, seats)?; cut.place(offset, bytes)?; let model = cut.finish(&constants)?;
// =============================================================================

//! **Where the weights wait.** The profile keeps the file's `BF16` matrices as stored; the engine
//! computes from half-precision planes whose heads are padded from 72 to 80 and whose two patch
//! taps are summed, which only the whole tensor can be turned into. So the cut stages the weights
//! span in host memory as its verified chunks arrive (about 0.9 GB for Qwen 3.8), and the seal
//! converts every plane under the engine's half rule — exact, or a subnormal rounding counted, any
//! other value refused by tensor name — builds the engine on the card and drops the staging. Nothing
//! reads the staging before the seal, and the seal runs only once every leaf is verified. NemoChonk Nano's tower computes from
//! its file's own tensors, so its cut stages nothing ([`NanoTowerWeights`]).
//!
//! **Where the image rows are.** The tower holds one row pool in host memory for every seat,
//! cut at the seal whatever the seats (room for two of the largest images, for NemoChonk Nano's tower five: `2 · max_rows ·
//! projection · 2` bytes, 83,886,080 for Qwen 3.8) and counted by the card's ledger as host memory:
//! the engine answers its rows in host memory already, and an attached text model's prefill reads
//! the rows it substitutes from here (`attach_tower`, ABI 38). The rows are half, the text model's
//! activation type (ADR-0065 Amendment A): the engine's last product stores half, so no conversion
//! is made here or at the substitution. **A seat's region is a contiguous range of the pool**
//! ([`RowPool`]), as large as the rows it holds: none until a window is admitted, then each window
//! takes a new range of exactly the rows the seat holds after it (first fit, whole 4,096-byte
//! units), carries the rows already held into it, writes its own rows after them and gives the old
//! range back. `drop_cross`, a seat's release and the model's release give the range back. No
//! contiguous range for a window is an ordinary `BUSY` (`tower-region-exhausted`) that moves
//! nothing; `max_rows` (4,096 rows, 40 MiB for Qwen 3.8) stays the most one seat may hold;
//! a seat of Nano's may hold the whole pool.

use std::io;
use std::ops::Range;
use std::time::Duration;

use super::nemochonk::tower::{self, NanoTowerCard, NanoTowerWeights};
use super::vision_tower::{
    AmdVisionShape, AmdVisionTowerEngine, HalfConversion, HalfMatrix, VISION_MAX_PATCHES,
    VisionBlockSource, VisionTowerRefusal, VisionTowerSource,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, CrossRegionRepr, FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
};
use tenta_execution_artifact::{
    NEMOCHONK_VISION_ARCHITECTURE, ResidentMetadata, VISION_PLANE_ENCODING, VisionMetadata,
};
use tenta_schedule::image_rows::WindowGrid;
use tenta_schedule::tower_walk::TowerWalk;

/// The widest grid side an image window may have (the oracle's bound: 128 patches, 4096 pixels).
pub(crate) const VISION_MAX_GRID_SIDE: usize = 128;

/// **Why a group 32 word on a tower seat was refused**: the seat's state (`BUSY`), the call
/// (`INVALID`), both before any work, or the card's failure, which leaves the seat with no region.
#[derive(Debug)]
pub(crate) enum VisionWordRefusal {
    Busy(String),
    Invalid(String),
    /// **An image whose rows the region cannot hold** (`image-rows-past-the-region: ... exceed
    /// ...`): the call's own input, `INVALID` as [`Self::Invalid`] is, typed apart so the plugin
    /// records it by a fixed rule and not by its words, which say "exceed".
    RowsPastRegion(String),
    /// **The pass stopped at a block's end within the window's cut budget** (ABI 91): the seat as it was, and the same
    /// window goes on.
    Stopped,
    Device(io::Error),
}

/// **One image window as the word carries it**: its flag word's kind and cut budget, values a patch, patches and grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageWindow {
    /// The flag word without its cut budget.
    pub flags: u32,
    /// The milliseconds after which the pass may stop at a block's end (ABI 91), zero for one run whole.
    pub cut_ms: u16,
    pub bins: u32,
    pub frames: u32,
    pub grid_width: u16,
    pub grid_height: u16,
}

fn refused(why: impl Into<String>) -> VisionTowerRefusal {
    VisionTowerRefusal::Shape(why.into())
}

/// Whether `metadata` is NemoChonk Nano's tower.
fn is_nano(metadata: &ResidentMetadata) -> bool {
    metadata.architecture_name == NEMOCHONK_VISION_ARCHITECTURE
}

/// How many of the largest images the row pool of NemoChonk Nano's tower holds. A request may carry several, each read at
/// its own size, and all of them are read before its prompt is, so one seat may hold the whole pool.
const NANO_POOL_IMAGES: usize = 5;

/// **What a tower takes and leaves**, as its windows are admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowFrame {
    /// Values of a patch.
    pub patch_values: usize,
    /// The most rows one image leaves, and the most a seat holds over all its images.
    pub max_rows: usize,
    pub seat_rows: usize,
    /// The most patches of one image and a side of it.
    pub max_patches: usize,
    pub max_side: usize,
    /// Whether a row lies between two lines of merged cells.
    pub breaks: bool,
}

impl WindowFrame {
    /// That of a Qwen tower whose seats hold `max_rows`.
    #[cfg(test)]
    pub(crate) const fn of_qwen(patch_values: usize, max_rows: usize) -> Self {
        Self {
            patch_values,
            max_rows,
            seat_rows: max_rows,
            max_patches: 4 * max_rows,
            max_side: VISION_MAX_GRID_SIDE,
            breaks: false,
        }
    }

    /// The rows that a grid of patches leaves, as the text model's prompt meets them.
    pub(crate) const fn grid_of(&self, (across, down): (u16, u16)) -> WindowGrid {
        if self.breaks {
            WindowGrid::with_breaks(across, down)
        } else {
            WindowGrid::of_patches(across, down)
        }
    }
}

/// **A tower's engine as the model drives it**, whichever family it computes.
pub(crate) trait TowerEngine: Send {
    /// The parts of a window's pass: the patches' way in, the blocks, and the rows' way out.
    fn parts(&self) -> usize;
    /// The bytes of its weights on the card.
    fn weights(&self) -> u64;
    /// `parts` of the pass of a window of `grid` patches; behind the last, `out` holds its FP16 rows. Parts that begin past
    /// the first go on with the window whose parts before them ran last: the caller holds that it is the same one.
    ///
    /// # Errors
    /// A window the engine does not take, or the card's failure.
    fn encode_image_into(
        &mut self,
        grid: (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), VisionTowerRefusal>;
}

impl TowerEngine for AmdVisionTowerEngine {
    fn parts(&self) -> usize {
        Self::parts(self)
    }
    fn weights(&self) -> u64 {
        self.bytes().weights
    }
    fn encode_image_into(
        &mut self,
        grid: (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), VisionTowerRefusal> {
        Self::encode_image_into(self, grid, patches, parts, out)
    }
}

impl TowerEngine for NanoTowerCard {
    fn parts(&self) -> usize {
        Self::parts(self)
    }
    fn weights(&self) -> u64 {
        Self::weights(self)
    }
    fn encode_image_into(
        &mut self,
        grid: (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), VisionTowerRefusal> {
        Self::encode_image_into(self, grid, patches, parts, out)
    }
}

/// **The engine's geometry from a vision block**: the block's widths, the patch vector, the
/// position table, the epsilon and the rotary base; refused unless the engine's programs compute
/// it and an image of the block's bound fits one window.
fn shape_of(vision: &VisionMetadata) -> Result<AmdVisionShape, VisionTowerRefusal> {
    let width = |value: u32| value as usize;
    let shape = AmdVisionShape {
        hidden: width(vision.hidden),
        heads: width(vision.heads),
        ffn: width(vision.feed_forward),
        blocks: width(vision.blocks),
        patch_values: width(vision.patch_values()),
        position_side: width(vision.position_side),
        output_width: width(vision.projection),
        layer_norm_eps: f32::from_bits(vision.epsilon_bits),
        rope_theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
    };
    shape.admit()?;
    if vision.spatial_merge != 2 {
        return Err(refused("a spatial merge other than two"));
    }
    if vision.max_patches() > VISION_MAX_PATCHES as u64 {
        return Err(refused(format!(
            "an image of {} patches; one window holds {VISION_MAX_PATCHES}",
            vision.max_patches()
        )));
    }
    Ok(shape)
}

/// **A tower's pricing from its resident metadata, before any load** (ABI 57 and 58): the working
/// set [`super::vision_tower::tower_working_set`] answers for the block's largest image, and the
/// weights the card holds ([`super::vision_tower::tower_weight_bytes`]), the shape and the window
/// bound the seal's cut reads ([`VisionCut::finish`]).
///
/// # Errors
/// A metadata with no vision block, a block the engine does not compute, or a window bound the
/// engine refuses ([`super::vision_tower::admit_window_bound`]).
pub(crate) fn tower_pricing(
    metadata: &ResidentMetadata,
) -> Result<(tenta_device::plugin::repr::WorkingSetRepr, u64), VisionTowerRefusal> {
    let vision = metadata
        .vision
        .as_ref()
        .ok_or_else(|| refused("a vision tower image carries the vision block"))?;
    if is_nano(metadata) {
        let shape = tower::shape_of(metadata)?;
        let working = tower::working_set(&shape).map_err(|past| refused(past.to_string()))?;
        return Ok((working, tower::weight_bytes(&shape)));
    }
    let shape = shape_of(vision)?;
    let max_patches =
        usize::try_from(vision.max_patches()).map_err(|_| refused("the image bound"))?;
    super::vision_tower::admit_window_bound(max_patches)?;
    Ok((
        super::vision_tower::tower_working_set(&shape, max_patches)
            .map_err(|past| refused(past.to_string()))?,
        super::vision_tower::tower_weight_bytes(&shape),
    ))
}

/// One source's bytes in `span` (the staged weights or the constants), held to its encoding,
/// span and element count.
fn source_bytes<'a>(
    metadata: &ResidentMetadata,
    span: &'a [u8],
    name: &str,
    destination_span: u32,
    encoding: u32,
    elements: usize,
) -> Result<&'a [u8], VisionTowerRefusal> {
    let source = metadata
        .sources
        .iter()
        .find(|source| source.name == name)
        .ok_or_else(|| refused(format!("the image has no `{name}`")))?;
    let width = if encoding == VISION_PLANE_ENCODING {
        2
    } else {
        4
    };
    let start = usize::try_from(source.destination_offset)
        .map_err(|_| refused(format!("`{name}` lies past this host's addresses")))?;
    if source.destination_span != destination_span
        || source.destination_encoding != encoding
        || source.destination_length != (elements * width) as u64
    {
        return Err(refused(format!(
            "`{name}` is not {elements} values of encoding {encoding}"
        )));
    }
    span.get(start..start + elements * width)
        .ok_or_else(|| refused(format!("`{name}` lies past its span")))
}

/// An `F32` constant of `count` values.
fn floats(
    metadata: &ResidentMetadata,
    constants: &[u8],
    name: &str,
    count: usize,
) -> Result<Vec<f32>, VisionTowerRefusal> {
    Ok(source_bytes(metadata, constants, name, 1, 0, count)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// A `BF16` plane of `rows` outputs over `columns` inputs, widened exactly and converted to half
/// under the engine's rule.
fn plane(
    metadata: &ResidentMetadata,
    weights: &[u8],
    name: &str,
    rows: usize,
    columns: usize,
    conversion: &mut HalfConversion,
) -> Result<HalfMatrix, VisionTowerRefusal> {
    let bytes = source_bytes(
        metadata,
        weights,
        name,
        0,
        VISION_PLANE_ENCODING,
        rows * columns,
    )?;
    HalfMatrix::convert(name, rows, columns, conversion, |r, row| {
        let Some(stored) = bytes.get(r * columns * 2..(r + 1) * columns * 2) else {
            return false;
        };
        for (value, bits) in row.iter_mut().zip(stored.as_chunks::<2>().0) {
            *value = f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16);
        }
        true
    })
}

/// **The engine's source from the staged weights and the constants**: every tensor found by its
/// own name, the planes converted to half (refused by tensor name where half does not hold a
/// value), the vectors and tables as stored.
///
/// # Errors
/// [`VisionTowerRefusal`] naming the first tensor that is missing, of another shape, or not
/// representable in half.
pub(crate) fn source_of(
    metadata: &ResidentMetadata,
    weights: &[u8],
    constants: &[u8],
) -> Result<VisionTowerSource, VisionTowerRefusal> {
    let vision = metadata
        .vision
        .as_ref()
        .ok_or_else(|| refused("a vision tower image carries the vision block"))?;
    let shape = shape_of(vision)?;
    let (h, f, m) = (shape.hidden, shape.ffn, shape.merged());
    let mut conversion = HalfConversion::default();
    let mut blocks = Vec::with_capacity(shape.blocks);
    for block in 0..shape.blocks {
        let name = |suffix: &str| format!("v.blk.{block}.{suffix}");
        let vector = |suffix: &str, count: usize| floats(metadata, constants, &name(suffix), count);
        blocks.push(VisionBlockSource {
            ln1_weight: vector("ln1.weight", h)?,
            ln1_bias: vector("ln1.bias", h)?,
            qkv: plane(
                metadata,
                weights,
                &name("attn_qkv.weight"),
                3 * h,
                h,
                &mut conversion,
            )?,
            qkv_bias: vector("attn_qkv.bias", 3 * h)?,
            out: plane(
                metadata,
                weights,
                &name("attn_out.weight"),
                h,
                h,
                &mut conversion,
            )?,
            out_bias: vector("attn_out.bias", h)?,
            ln2_weight: vector("ln2.weight", h)?,
            ln2_bias: vector("ln2.bias", h)?,
            up: plane(
                metadata,
                weights,
                &name("ffn_up.weight"),
                f,
                h,
                &mut conversion,
            )?,
            up_bias: vector("ffn_up.bias", f)?,
            down: plane(
                metadata,
                weights,
                &name("ffn_down.weight"),
                h,
                f,
                &mut conversion,
            )?,
            down_bias: vector("ffn_down.bias", h)?,
        });
    }
    let taps = h * shape.patch_values;
    let source = VisionTowerSource {
        shape,
        patch_taps: [
            floats(metadata, constants, "v.patch_embd.weight", taps)?,
            floats(metadata, constants, "v.patch_embd.weight.1", taps)?,
        ],
        patch_bias: floats(metadata, constants, "v.patch_embd.bias", h)?,
        position_table: floats(
            metadata,
            constants,
            "v.position_embd.weight",
            shape.position_side * shape.position_side * h,
        )?,
        blocks,
        post_ln_weight: floats(metadata, constants, "v.post_ln.weight", h)?,
        post_ln_bias: floats(metadata, constants, "v.post_ln.bias", h)?,
        merger_up: plane(metadata, weights, "mm.0.weight", m, m, &mut conversion)?,
        merger_up_bias: floats(metadata, constants, "mm.0.bias", m)?,
        merger_down: plane(
            metadata,
            weights,
            "mm.2.weight",
            shape.output_width,
            m,
            &mut conversion,
        )?,
        merger_down_bias: floats(metadata, constants, "mm.2.bias", shape.output_width)?,
        conversion,
    };
    source.check()?;
    Ok(source)
}

/// Where a tower's weights span goes as it arrives: into host memory, for the seal to convert, or onto the card as it is
/// stored.
enum Arriving {
    Staged(Vec<u8>),
    Placed(Box<NanoTowerWeights>),
}

/// **The weights span between its cut and the seal**, taken as the load's verified chunks arrive.
pub(crate) struct VisionCut {
    context: NativeContext,
    metadata: ResidentMetadata,
    seats: usize,
    arriving: Arriving,
}

impl VisionCut {
    /// Cuts the staging for `metadata`'s weights span, for `seats` seats on `context`'s card.
    ///
    /// # Errors
    /// A vision block the engine does not compute, no seat, or a staging the host refuses.
    pub(crate) fn new(
        context: &NativeContext,
        metadata: &ResidentMetadata,
        seats: usize,
    ) -> Result<Self, VisionTowerRefusal> {
        let vision = metadata
            .vision
            .as_ref()
            .ok_or_else(|| refused("a vision tower image carries the vision block"))?;
        if seats == 0 {
            return Err(refused("a vision tower load of no seat"));
        }
        let cut = |arriving| Self {
            context: context.clone(),
            metadata: metadata.clone(),
            seats,
            arriving,
        };
        if is_nano(metadata) {
            let weights = NanoTowerWeights::cut(context, metadata)?;
            return Ok(cut(Arriving::Placed(Box::new(weights))));
        }
        shape_of(vision)?;
        let end = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .map(|source| source.destination_offset + source.destination_length)
            .max()
            .ok_or_else(|| refused("a vision tower image with no planes"))?;
        let length = usize::try_from(end).map_err(|_| refused("the weights span"))?;
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(length)
            .map_err(|_| refused("the host refused the weights span's staging"))?;
        staged.resize(length, 0);
        Ok(cut(Arriving::Staged(staged)))
    }

    /// The bytes of the weights span.
    pub(crate) fn arena_bytes(&self) -> u64 {
        match &self.arriving {
            Arriving::Staged(staged) => staged.len() as u64,
            Arriving::Placed(weights) => weights.span_bytes(),
        }
    }

    /// Places one verified-or-being-verified weights write at its span offset.
    ///
    /// # Errors
    /// A write past the span.
    pub(crate) fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let staged = match &mut self.arriving {
            Arriving::Staged(staged) => staged,
            Arriving::Placed(weights) => return weights.place(offset, bytes),
        };
        let at = usize::try_from(offset)
            .ok()
            .filter(|at| {
                at.checked_add(bytes.len())
                    .is_some_and(|end| end <= staged.len())
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a vision tower weights write past its span",
                )
            })?;
        staged[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// **The model**: the source built from the staged planes and `constants`, the engine on the
    /// card for the block's largest image, the row pool every seat's region is cut from; the
    /// staging dropped.
    /// Called by the seal alone, after every leaf is verified.
    ///
    /// # Errors
    /// A tensor of another geometry or not representable in half, or the card's refusal.
    pub(crate) fn finish(self, constants: &[u8]) -> Result<AmdVisionModel, VisionTowerRefusal> {
        let vision = self
            .metadata
            .vision
            .as_ref()
            .ok_or_else(|| refused("a vision tower image carries the vision block"))?;
        let (max_rows, width) = (vision.max_rows as usize, vision.projection as usize);
        let (engine, max_patches, max_side): (Box<dyn TowerEngine>, _, _) = match self.arriving {
            Arriving::Staged(staged) => {
                let source = source_of(&self.metadata, &staged, constants)?;
                drop(staged);
                let max_patches = usize::try_from(vision.max_patches())
                    .map_err(|_| refused("the image bound"))?;
                let engine = AmdVisionTowerEngine::new(&self.context, &source, max_patches)?;
                (Box::new(engine), max_patches, VISION_MAX_GRID_SIDE)
            }
            Arriving::Placed(weights) => {
                let engine = NanoTowerCard::open(*weights, constants)?;
                let shape = *engine.shape();
                (Box::new(engine), shape.most_patches(), shape.side)
            }
        };
        let breaks = is_nano(&self.metadata);
        let images = if breaks { NANO_POOL_IMAGES } else { 2 };
        let frame = WindowFrame {
            patch_values: vision.patch_values() as usize,
            max_rows,
            seat_rows: if breaks { images * max_rows } else { max_rows },
            max_patches,
            max_side,
            breaks,
        };
        // one row pool for every seat, zeroed; no seat holds a range until a window is admitted
        let mut pool = MemoryBuffer::allocate(
            &self.context,
            pool_bytes(images, max_rows, width),
            MemoryKind::HostData,
        )?;
        pool.zero()?;
        let regions = RowPool::new(pool, self.seats, width);
        Ok(AmdVisionModel {
            opened_with: self.context.opened_with(),
            context: self.context,
            walk: TowerWalk::of(engine.parts() - 2),
            engine,
            frame,
            width,
            regions,
            seats: vec![VisionSeat::default(); self.seats],
        })
    }
}

/// **What one seat's region holds**: the rows written, each window's patch grid in call order, and
/// the rows the paired text seat's prompt has consumed (ABI 38 `attach_tower`; zero until an
/// attached text model reads the region, and while it is zero another window may be appended).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VisionSeat {
    pub rows: usize,
    pub windows: Vec<(u16, u16)>,
    pub consumed: usize,
}

/// **The unit the row pool is cut in**: a region is a whole number of these.
pub(crate) const POOL_UNIT: u64 = 4096;

/// **The units a region of `rows` rows of `width` half values takes**: the rows' bytes rounded up
/// to a whole [`POOL_UNIT`].
#[must_use]
pub(crate) const fn region_units(rows: usize, width: usize) -> u64 {
    ((rows * width * 2) as u64).div_ceil(POOL_UNIT)
}

/// **The bytes of the tower's one row pool**: room for `images` of the largest images, whatever the
/// seats (two are `2 · max_rows · width · 2`, 83,886,080 bytes for Qwen 3.8), rounded up to a unit.
#[must_use]
pub(crate) const fn pool_bytes(images: usize, max_rows: usize, width: usize) -> u64 {
    region_units(images * max_rows, width) * POOL_UNIT
}

/// **What the pool's storage answers**: the bytes allocated, a writable byte view and a read. The
/// card's host-memory allocation in production; a plain vector in the card-free tests.
pub(crate) trait RegionStorage {
    /// The bytes this storage holds, as allocated.
    fn allocated(&self) -> u64;
    /// A writable view of `length` bytes at `offset`.
    fn view_mut(&mut self, offset: usize, length: usize) -> io::Result<&mut [u8]>;
    /// Copies the bytes at `offset` into `into`.
    fn read_into(&self, offset: usize, into: &mut [u8]) -> io::Result<()>;
}

impl RegionStorage for MemoryBuffer {
    fn allocated(&self) -> u64 {
        self.size() as u64
    }

    fn view_mut(&mut self, offset: usize, length: usize) -> io::Result<&mut [u8]> {
        self.byte_window_mut(offset, length)
    }

    fn read_into(&self, offset: usize, into: &mut [u8]) -> io::Result<()> {
        self.read(offset, into)
    }
}

/// **Why a region did not grow**; in every case the seat's range and rows are as they were.
#[derive(Debug)]
pub(crate) enum GrowRefusal<E> {
    /// No contiguous range of the pool holds the grown region (`tower-region-exhausted`), even when
    /// the free units together would: a retry once another seat gives its range back may find one.
    Exhausted(String),
    /// The rows already held could not be carried into the grown range.
    Carry(io::Error),
    /// The writer of the new rows refused.
    Write(E),
}

/// **A seat's range of the pool**, in units: where it starts and how many it spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolRange {
    pub start: u64,
    pub units: u64,
}

/// **The ranges cut from a pool of `capacity` units, first fit.** Pure arithmetic, so every rule
/// is reached without a card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RangeAllocator {
    /// The units ranges may be cut from (the whole pool in production; a test may cut it short).
    capacity: u64,
    /// Each seat's range, if it holds one.
    ranges: Vec<Option<PoolRange>>,
}

impl RangeAllocator {
    /// `seats` seats, none holding a range, over `capacity` units.
    pub(crate) fn new(seats: usize, capacity: u64) -> Self {
        Self {
            capacity,
            ranges: vec![None; seats],
        }
    }

    /// The units ranges may be cut from.
    pub(crate) const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// `seat`'s range, if it holds one.
    pub(crate) fn range(&self, seat: usize) -> Option<PoolRange> {
        self.ranges.get(seat).copied().flatten()
    }

    /// The units every seat's range spans together.
    pub(crate) fn units_in_use(&self) -> u64 {
        self.ranges.iter().flatten().map(|range| range.units).sum()
    }

    /// **The first gap of at least `units` units**, every held range counted (a seat's old range
    /// included, so a grown range never overlaps the rows it is carried from); `None` when no gap
    /// is that long, however many units are free in all.
    #[cfg(test)]
    pub(crate) fn first_fit(&self, units: u64) -> Option<u64> {
        self.first_fit_beside(units, None)
    }

    /// [`Self::first_fit`] with `except`'s own range counted as free: the range a seat that holds
    /// no row may give up for the one it is cut.
    pub(crate) fn first_fit_beside(&self, units: u64, except: Option<usize>) -> Option<u64> {
        self.gaps(except)
            .find(|(_, length)| *length >= units)
            .map(|(start, _)| start)
    }

    /// **The longest gap**, in units, `except`'s own range counted as free.
    pub(crate) fn largest_gap(&self, except: Option<usize>) -> u64 {
        self.gaps(except)
            .map(|(_, length)| length)
            .max()
            .unwrap_or(0)
    }

    /// Every gap between the held ranges, `(start, units)` in address order, `except`'s own range
    /// counted as free.
    fn gaps(&self, except: Option<usize>) -> impl Iterator<Item = (u64, u64)> {
        let mut held: Vec<PoolRange> = self
            .ranges
            .iter()
            .enumerate()
            .filter(|(seat, _)| Some(*seat) != except)
            .filter_map(|(_, range)| *range)
            .collect();
        held.sort_unstable_by_key(|range| range.start);
        let capacity = self.capacity;
        let mut at = 0_u64;
        held.into_iter()
            .map(|range| (range.start, range.start + range.units))
            .chain(std::iter::once((capacity, capacity)))
            .filter_map(move |(start, end)| {
                let gap = (at, start.saturating_sub(at));
                at = at.max(end);
                (gap.1 > 0).then_some(gap)
            })
    }

    /// Records `range` as `seat`'s, replacing (and so freeing) the one it held.
    pub(crate) fn assign(&mut self, seat: usize, range: PoolRange) {
        if let Some(held) = self.ranges.get_mut(seat) {
            *held = Some(range);
        }
    }

    /// **Gives `seat`'s range back**, if it holds one.
    pub(crate) fn release(&mut self, seat: usize) {
        if let Some(held) = self.ranges.get_mut(seat) {
            *held = None;
        }
    }

    /// Cuts the units ranges may be cut from to `units`, at most the pool's; for the tests.
    #[cfg(test)]
    pub(crate) fn set_capacity(&mut self, units: u64) {
        self.capacity = units;
    }
}

/// **The tower's one row pool and every seat's range of it.**
///
/// One host allocation for the whole model, cut at the seal whatever the seats: a seat's region is
/// a contiguous range of it. A grow takes a new range of exactly the rows held after it (first fit,
/// whole units), carries the held rows into it, has the writer fill the new rows after them, and
/// only then gives the old range back, so a refusal at any step leaves the seat as it was; a
/// release gives the range back. The pool's bytes are what the ledger charges; the units in use
/// are a figure of their own.
pub(crate) struct RowPool<S> {
    /// Half values a row.
    width: usize,
    storage: S,
    ranges: RangeAllocator,
}

impl<S: RegionStorage> RowPool<S> {
    /// A pool over `storage` (its whole allocation, in units) for `seats` seats of rows `width` half
    /// values wide, no seat holding a range.
    pub(crate) fn new(storage: S, seats: usize, width: usize) -> Self {
        let capacity = storage.allocated() / POOL_UNIT;
        Self {
            width,
            storage,
            ranges: RangeAllocator::new(seats, capacity),
        }
    }

    /// **The pool's bytes**, held whatever the seats hold.
    pub(crate) fn pool_bytes(&self) -> u64 {
        self.storage.allocated()
    }

    /// The bytes the seats' ranges span now.
    #[cfg(test)]
    pub(crate) fn bytes_in_use(&self) -> u64 {
        self.ranges.units_in_use() * POOL_UNIT
    }

    /// The pool's storage, for the placement report.
    pub(crate) const fn storage(&self) -> &S {
        &self.storage
    }

    /// The seats' ranges.
    #[cfg(test)]
    pub(crate) const fn ranges(&self) -> &RangeAllocator {
        &self.ranges
    }

    /// Cuts the units ranges may be cut from to `bytes` (whole units, at most the pool's); for the
    /// tests.
    #[cfg(test)]
    pub(crate) fn set_capacity(&mut self, bytes: u64) {
        self.ranges
            .set_capacity((bytes / POOL_UNIT).min(self.storage.allocated() / POOL_UNIT));
    }

    /// **Promises `seat` a range of exactly `rows` rows now** (ABI 15 `reserve_seat` on a tower
    /// seat that holds no row): the range is cut at once, so the windows that follow write into it
    /// in place, with no move and no fragmentation to meet. A range the seat already held is given
    /// up for the new one (counted as free while it is cut); zero rows gives the range back.
    /// Answers `None` when granted, or the shortfall `(rows, room)` in rows, `room` the rows of the
    /// longest gap (the pool's own rows when `rows` is more than the whole pool), the seat's range
    /// unchanged.
    pub(crate) fn reserve(&mut self, seat: usize, rows: usize) -> Option<(usize, usize)> {
        if seat >= self.ranges.ranges.len() {
            return Some((rows, 0));
        }
        if rows == 0 {
            self.ranges.release(seat);
            return None;
        }
        let units = region_units(rows, self.width);
        if let Some(start) = self.ranges.first_fit_beside(units, Some(seat)) {
            self.ranges.assign(seat, PoolRange { start, units });
            return None;
        }
        let room = if units > self.ranges.capacity() {
            self.ranges.capacity()
        } else {
            self.ranges.largest_gap(Some(seat))
        };
        Some((rows, self.rows_in(room)))
    }

    /// The whole rows `units` units hold.
    const fn rows_in(&self, units: u64) -> usize {
        (units * POOL_UNIT) as usize / (self.width * 2)
    }

    /// **Grows `seat`'s region from `held` rows to `held + added`**: in place when the seat's range
    /// holds them (a promise [`Self::reserve`] cut, or room left in it); otherwise a new range of
    /// exactly those rows, the held rows carried into it, `write` given the new rows' bytes, and the
    /// old range given back only once both have answered.
    ///
    /// # Errors
    /// [`GrowRefusal`]; the seat's range and rows are unchanged by every one.
    pub(crate) fn grow<E>(
        &mut self,
        seat: usize,
        held: usize,
        added: usize,
        write: impl FnOnce(&mut [u8]) -> Result<(), E>,
    ) -> Result<(), GrowRefusal<E>> {
        let carry = |why: &str| {
            GrowRefusal::Carry(io::Error::new(io::ErrorKind::InvalidInput, why.to_owned()))
        };
        if seat >= self.ranges.ranges.len() {
            return Err(carry("a seat outside the tower's"));
        }
        let old = self.ranges.range(seat);
        let (held_bytes, added_bytes) = (held * self.width * 2, added * self.width * 2);
        if held_bytes > 0 && old.is_none_or(|old| old.units * POOL_UNIT < held_bytes as u64) {
            return Err(carry("rows held past the seat's range"));
        }
        let units = region_units(held + added, self.width);
        // the seat's own range holds the rows: written in place, nothing moves
        if let Some(old) = old.filter(|old| old.units >= units) {
            let rows = self
                .storage
                .view_mut((old.start * POOL_UNIT) as usize + held_bytes, added_bytes)
                .map_err(GrowRefusal::Carry)?;
            return write(rows).map_err(GrowRefusal::Write);
        }
        let free = self.ranges.capacity() - self.ranges.units_in_use();
        // a range that holds no row is given up for the new one; one that holds rows is carried
        // from, so it is counted as held and never overlapped
        let except = (held_bytes == 0).then_some(seat);
        let Some(start) = self.ranges.first_fit_beside(units, except) else {
            return Err(GrowRefusal::Exhausted(format!(
                "tower-region-exhausted: no contiguous range of {} bytes for {} rows in the {} byte \
                 row pool ({} bytes free in all{})",
                units * POOL_UNIT,
                held + added,
                self.ranges.capacity() * POOL_UNIT,
                free * POOL_UNIT,
                if free >= units { ", fragmented" } else { "" },
            )));
        };
        let at = (start * POOL_UNIT) as usize;
        if let Some(old) = old.filter(|_| held_bytes > 0) {
            // the old and the new range never overlap: the first fit counted the old one as held
            let from = (old.start * POOL_UNIT) as usize;
            let (low, length) = (from.min(at), from.max(at) + held_bytes - from.min(at));
            let span = self
                .storage
                .view_mut(low, length)
                .map_err(GrowRefusal::Carry)?;
            span.copy_within(from - low..from - low + held_bytes, at - low);
        }
        let rows = self
            .storage
            .view_mut(at + held_bytes, added_bytes)
            .map_err(GrowRefusal::Carry)?;
        write(rows).map_err(GrowRefusal::Write)?;
        self.ranges.assign(seat, PoolRange { start, units });
        Ok(())
    }

    /// **Gives `seat`'s range back to the pool**, if it holds one.
    pub(crate) fn release(&mut self, seat: usize) {
        self.ranges.release(seat);
    }

    /// **Copies rows `first .. first + count` of `seat`'s region into `into`** (`count · width · 2`
    /// bytes), read at the pool's base plus the seat's offset. Nothing is read for no row.
    ///
    /// # Errors
    /// A seat with no range, or rows past its range.
    pub(crate) fn read(
        &self,
        seat: usize,
        first: usize,
        count: usize,
        into: &mut [u8],
    ) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let range = self.ranges.range(seat).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "image rows asked of a tower seat with no range",
            )
        })?;
        let row = self.width * 2;
        if (first + count) * row > (range.units * POOL_UNIT) as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "image rows past the tower seat's range",
            ));
        }
        self.storage
            .read_into((range.start * POOL_UNIT) as usize + first * row, into)
    }
}

/// **The vision tower resident on one card**: the engine, and the row pool each seat's image rows
/// are a range of.
pub struct AmdVisionModel {
    context: NativeContext,
    opened_with: u64,
    engine: Box<dyn TowerEngine>,
    /// The window the engine stopped in at a block's end (ABI 91), and what a block takes.
    walk: TowerWalk,
    frame: WindowFrame,
    width: usize,
    regions: RowPool<MemoryBuffer>,
    seats: Vec<VisionSeat>,
}

// SAFETY: as for `AmdVisionTowerEngine`: the buffers are mapped KFD allocations owned by the
// process, and the model is reached by one thread at a time (inside `AmdBackend`'s mutex, or by the
// one step word that holds it).
unsafe impl Send for AmdVisionModel {}

/// **Whether a window may be appended to a seat that holds `seat`**, and the rows it adds: an image
/// window of the model's patch vector on an even grid of at most `frame`'s side whose product is its
/// patches, on a seat whose rows were not consumed, that stays within the rows of `frame`. A pure decision, so every refusal is reached without a card.
pub(crate) fn admit_window(
    window: &ImageWindow,
    values: usize,
    frame: &WindowFrame,
    seat: &VisionSeat,
) -> Result<usize, VisionWordRefusal> {
    let WindowFrame {
        patch_values,
        seat_rows,
        max_side,
        ..
    } = *frame;
    if window.flags != FEATURE_WINDOW_FLAG_IMAGE_PATCHES {
        return Err(VisionWordRefusal::Invalid(
            "a vision tower takes image windows only (FLAG_IMAGE_PATCHES): a mel window is refused"
                .to_owned(),
        ));
    }
    if window.bins as usize != patch_values {
        return Err(VisionWordRefusal::Invalid(format!(
            "a patch of {} values; this tower's patch vector is {patch_values}",
            window.bins
        )));
    }
    let (w, h) = (
        usize::from(window.grid_width),
        usize::from(window.grid_height),
    );
    if w == 0
        || h == 0
        || !w.is_multiple_of(2)
        || !h.is_multiple_of(2)
        || w > max_side
        || h > max_side
        || w * h != window.frames as usize
        || values != w * h * patch_values
    {
        return Err(VisionWordRefusal::Invalid(format!(
            "a {w} x {h} grid of {} patches: the sides are even, at most {max_side}, and \
             their product is the patches",
            window.frames
        )));
    }
    if seat.consumed > 0 {
        return Err(VisionWordRefusal::Busy(
            "a prompt word consumed this region's rows: no window is appended after it".to_owned(),
        ));
    }
    let grid = (window.grid_width, window.grid_height);
    let added = frame.grid_of(grid).rows();
    if seat.rows + added > seat_rows {
        return Err(VisionWordRefusal::RowsPastRegion(format!(
            "image-rows-past-the-region: {} rows held and {added} more exceed the {seat_rows} a seat \
             holds",
            seat.rows
        )));
    }
    Ok(added)
}

impl AmdVisionModel {
    /// The card this model runs on.
    #[must_use]
    pub(crate) const fn card(&self) -> &NativeContext {
        &self.context
    }

    /// **What `get_cross_region` answers**: rows of the projection's width, several windows to a
    /// region, image windows of the model's patch vector up to the most patches one image holds,
    /// and the most bytes a seat's region may hold (it holds only the rows written, a range of the
    /// tower's [`RowPool`]).
    #[must_use]
    pub(crate) fn cross_region(&self) -> CrossRegionRepr {
        CrossRegionRepr {
            struct_size: std::mem::size_of::<CrossRegionRepr>(),
            needs_cross: 1,
            bins: self.frame.patch_values as u32,
            frames: self.frame.max_patches as u32,
            cross_positions: self.frame.max_rows as u32,
            bytes: self.region_bytes(),
            flags: CROSS_REGION_FLAG_EMBEDDING_ROWS
                | CROSS_REGION_FLAG_MULTI_WINDOW
                | CROSS_REGION_FLAG_IMAGE_WINDOWS,
            row_width: self.width as u32,
        }
    }

    /// The most bytes one seat's region may hold: `max_rows` rows of half values.
    #[must_use]
    pub(crate) const fn region_bytes(&self) -> u64 {
        (self.frame.max_rows * self.width * 2) as u64
    }

    /// **Runs one image window into `seat`'s region**, after the rows it holds, and answers the
    /// rows this call added. The region moves to a range of exactly the rows held after the call
    /// once the window is admitted ([`RowPool::grow`]). **A window with a cut budget** (ABI 91) may stop at a block's end,
    /// the seat and its range as they were; the same window goes on from there.
    ///
    /// # Errors
    /// [`VisionWordRefusal::Stopped`] for a pass that stopped;
    /// [`VisionWordRefusal::Busy`] or [`VisionWordRefusal::Invalid`] before any work (see
    /// [`admit_window`]); `Busy` naming `tower-region-exhausted` when no contiguous range of the
    /// pool holds the grown region, the seat unchanged; or the card's failure, which leaves the seat
    /// with no region.
    pub(crate) fn encode(
        &mut self,
        seat: usize,
        window: &ImageWindow,
        values: &[f32],
    ) -> Result<usize, VisionWordRefusal> {
        let held = self
            .seats
            .get(seat)
            .ok_or_else(|| VisionWordRefusal::Invalid("a seat outside the tower's".to_owned()))?;
        let added = admit_window(window, values.len(), &self.frame, held)?;
        let first = held.rows;
        let (w, h) = (
            usize::from(window.grid_width),
            usize::from(window.grid_height),
        );
        let walked = (seat as u32, [w, h]);
        let budget = (window.cut_ms > 0).then(|| Duration::from_millis(u64::from(window.cut_ms)));
        let (engine, walk) = (&mut self.engine, &mut self.walk);
        let stood = walk.stands(walked, values);
        let segment = walk.segment(stood, w * h, budget);
        let grown = self.regions.grow(seat, first, added, |rows| {
            engine.encode_image_into((w, h), values, segment.from..segment.to, rows)?;
            if walk.ran(segment, walked, values) {
                Ok(())
            } else {
                Err(VisionTowerRefusal::Stopped)
            }
        });
        let state = &mut self.seats[seat];
        match grown {
            Ok(()) => {
                state.rows += added;
                state.windows.push((window.grid_width, window.grid_height));
                Ok(added)
            }
            // no contiguous range holds the grown region: nothing moved, a retry may find one
            Err(GrowRefusal::Exhausted(why)) => Err(VisionWordRefusal::Busy(why)),
            // the held rows could not be carried: nothing moved
            Err(GrowRefusal::Carry(error)) => Err(VisionWordRefusal::Invalid(format!(
                "the tower seat's rows could not be carried into its grown range: {error}"
            ))),
            Err(GrowRefusal::Write(VisionTowerRefusal::Stopped)) => Err(VisionWordRefusal::Stopped),
            Err(GrowRefusal::Write(VisionTowerRefusal::Device(error))) => {
                self.walk.forget();
                *state = VisionSeat::default();
                self.regions.release(seat);
                Err(VisionWordRefusal::Device(error))
            }
            // every rule the engine checks was admitted above: a refusal here is the call's
            Err(GrowRefusal::Write(other)) => Err(VisionWordRefusal::Invalid(other.to_string())),
        }
    }

    /// **`reserve_seat` on a tower seat** (the host's promise of an image's rows before its
    /// windows): `rows` rows of the pool cut for `seat` now, `None` when granted or the shortfall
    /// `(rows, room)` in rows ([`RowPool::reserve`]); zero rows gives the promise back. A seat whose
    /// range holds rows keeps it on a zero (only `drop_cross` gives rows back).
    ///
    /// # Errors
    /// A seat outside the model's, or a promise of rows to a seat that holds rows (`INVALID`: the
    /// host drops the region first).
    pub(crate) fn reserve(
        &mut self,
        seat: usize,
        rows: usize,
    ) -> Result<Option<(usize, usize)>, VisionWordRefusal> {
        let held = self
            .seats
            .get(seat)
            .ok_or_else(|| VisionWordRefusal::Invalid("a seat outside the tower's".to_owned()))?;
        if held.rows > 0 {
            if rows == 0 {
                return Ok(None);
            }
            return Err(VisionWordRefusal::Invalid(format!(
                "tower-seat-holds-rows: a promise of {rows} rows to a tower seat holding {} rows; \
                 the host drops its region first",
                held.rows
            )));
        }
        Ok(self.regions.reserve(seat, rows))
    }

    /// **`drop_cross`**: the seat's region given back (its range of the pool, rows, windows and
    /// consumed count), and a window of the seat's the engine stopped in given up.
    ///
    /// # Errors
    /// A seat outside the model's.
    pub(crate) fn drop_region(&mut self, seat: usize) -> Result<(), VisionWordRefusal> {
        *self
            .seats
            .get_mut(seat)
            .ok_or_else(|| VisionWordRefusal::Invalid("a seat outside the tower's".to_owned()))? =
            VisionSeat::default();
        self.walk.give_up(seat as u32);
        self.regions.release(seat);
        Ok(())
    }

    /// The bytes the seats' ranges of the pool span now.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn region_bytes_in_use(&self) -> u64 {
        self.regions.bytes_in_use()
    }

    /// `seat`'s range of the pool, if it holds one.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn region_range(&self, seat: usize) -> Option<PoolRange> {
        self.regions.ranges().range(seat)
    }

    /// Cuts the pool the seats' ranges are taken from to `bytes` (whole units, at most the pool's;
    /// the pool's own bytes lift the cut): a window no contiguous range under it holds is refused
    /// `tower-region-exhausted`. The pool's allocation and its charge are unchanged.
    #[cfg(test)]
    pub(crate) fn set_region_capacity(&mut self, bytes: u64) {
        self.regions.set_capacity(bytes);
    }

    /// What `seat` holds.
    #[must_use]
    pub(crate) fn seat(&self, seat: usize) -> Option<&VisionSeat> {
        self.seats.get(seat)
    }

    /// The rows of each window `seat` holds, in call order.
    #[must_use]
    pub(crate) fn grids(&self, seat: usize) -> Vec<WindowGrid> {
        let windows = self.seats.get(seat).map(|held| held.windows.as_slice());
        let windows = windows.unwrap_or_default().iter();
        windows.map(|&grid| self.frame.grid_of(grid)).collect()
    }

    /// The width of one row: the projection's, which an attached text model's hidden width must
    /// equal (ABI 38 `tower-mismatch`).
    #[must_use]
    pub(crate) const fn row_width(&self) -> usize {
        self.width
    }

    /// The seats this tower holds regions for (ABI 38 `tower-seats`).
    #[must_use]
    pub(crate) fn seat_count(&self) -> usize {
        self.seats.len()
    }

    /// **Records what the paired text seat consumed of `seat`'s rows** (ABI 38): a seat whose rows a
    /// prompt has begun to read takes no further window (`BUSY`), until the text seat is cut to
    /// nothing or the region dropped.
    pub(crate) fn set_consumed(&mut self, seat: usize, consumed: usize) {
        if let Some(held) = self.seats.get_mut(seat) {
            held.consumed = consumed;
        }
    }

    /// **The rows `seat` holds**, `rows · width` values in window order, each half value widened
    /// to `f32` exactly.
    ///
    /// # Errors
    /// A seat outside the model's, or a region the host cannot read.
    #[cfg(test)]
    pub(crate) fn rows(&self, seat: usize) -> io::Result<Vec<f32>> {
        let state = self.seats.get(seat).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "a seat outside the tower's")
        })?;
        Ok(self
            .half_rows(seat, 0, state.rows)?
            .into_iter()
            .map(crate::kernels::whisper_runner::half_value)
            .collect())
    }

    /// **Rows `first .. first + count` of `seat`'s region as half bits**, row-major: what an
    /// attached text model's prefill substitutes (ABI 38). Read under the backend's lock, so no
    /// window is being written into the seat meanwhile.
    ///
    /// # Errors
    /// A seat outside the model's, rows past the ones it holds, or a region the host cannot read.
    pub(crate) fn half_rows(
        &self,
        seat: usize,
        first: usize,
        count: usize,
    ) -> io::Result<Vec<u16>> {
        let Some(state) = self.seats.get(seat) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a seat outside the tower's",
            ));
        };
        if first.checked_add(count).is_none_or(|end| end > state.rows) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "image rows past the ones the tower's seat holds",
            ));
        }
        let mut bytes = vec![0_u8; count * self.width * 2];
        self.regions.read(seat, first, count, &mut bytes)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bits| u16::from_le_bytes(*bits))
            .collect())
    }

    /// **The pool behind the seats**: none in blocks — a seat's region is a range of the tower's one
    /// row pool — and the row pool's bytes, held whatever the seats hold.
    #[must_use]
    pub(crate) fn kv_pool(&self) -> crate::kernels::chunk::KvPool {
        crate::kernels::chunk::KvPool::reported(
            0,
            0,
            self.regions.pool_bytes(),
            None,
            crate::kernels::chunk::KvPoolSize::Whole,
            None,
        )
    }

    /// **Where this model put what it needed**, off the card's ledger, as every engine reports it:
    /// the planes and vectors whole on the card, the row pool (host memory) as the cache, the
    /// engine's working buffers the rest of what the card's ledger counts.
    ///
    /// # Errors
    /// The card's refusal to answer its memory.
    pub(crate) fn placement(
        &self,
    ) -> io::Result<(
        crate::kernels::chunk::Placement,
        crate::memory::RetentionReport,
    )> {
        let ledger = self.context.resident();
        let weights = self.engine.weights();
        let plan = crate::kernels::chunk::Placement::reported(
            self.opened_with,
            self.context.device_memory()?.available(),
            weights,
            weights,
            0,
            &[std::slice::from_ref(self.regions.storage())],
            ledger.on_the_card(),
            ledger.in_host_memory(),
        );
        Ok((plan, self.context.retention_report()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATCH: usize = 768;

    fn window(flags: u32, bins: u32, w: u16, h: u16) -> ImageWindow {
        ImageWindow {
            flags,
            cut_ms: 0,
            bins,
            frames: u32::from(w) * u32::from(h),
            grid_width: w,
            grid_height: h,
        }
    }

    fn admitted(window: ImageWindow, seat: &VisionSeat) -> Result<usize, VisionWordRefusal> {
        let values = window.frames as usize * window.bins as usize;
        admit_window(&window, values, &WindowFrame::of_qwen(PATCH, 4096), seat)
    }

    /// **An image window adds a quarter of its patches as rows, and appends while nothing is
    /// consumed**: 8 x 6 adds 12, after 4,084 rows it still fits, after 4,085 it is refused by
    /// name, and a consumed region takes no window (`BUSY`).
    #[test]
    fn an_image_window_adds_its_merged_rows_up_to_the_regions_bound() {
        let image = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 8, 6);
        assert_eq!(admitted(image, &VisionSeat::default()).ok(), Some(12));
        let mut held = VisionSeat {
            rows: 4084,
            windows: vec![(128, 128)],
            consumed: 0,
        };
        assert_eq!(admitted(image, &held).ok(), Some(12));
        held.rows = 4085;
        assert!(matches!(
            admitted(image, &held),
            Err(VisionWordRefusal::RowsPastRegion(why)) if why.contains("image-rows-past-the-region")
        ));
        held.rows = 12;
        held.consumed = 1;
        assert!(matches!(
            admitted(image, &held),
            Err(VisionWordRefusal::Busy(_))
        ));
        // the largest window, 128 x 128, is the whole region at once
        let largest = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 128, 128);
        assert_eq!(admitted(largest, &VisionSeat::default()).ok(), Some(4096));
    }

    /// **A seat of a tower whose requests carry several pictures holds them all** (NemoChonk Nano's): a page of 68 x 88
    /// patches behind a map of 110 x 84, more rows together than the largest picture leaves, and the window that passes
    /// the seat's rows is refused.
    ///
    /// **Mutation.** Hold a seat to the rows of one image: this fails.
    #[test]
    fn a_seat_holds_the_rows_of_several_pictures() {
        let frame = WindowFrame {
            patch_values: PATCH,
            max_rows: 3079,
            seat_rows: NANO_POOL_IMAGES * 3079,
            max_patches: 12_100,
            max_side: 110,
            breaks: true,
        };
        let admit = |across, down, rows| {
            let window = window(
                FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
                PATCH as u32,
                across,
                down,
            );
            let seat = VisionSeat {
                rows,
                ..VisionSeat::default()
            };
            let values = window.frames as usize * PATCH;
            admit_window(&window, values, &frame, &seat)
        };
        let map = admit(110, 84, 0).expect("the first picture");
        assert_eq!(map, 55 * 42 + 41);
        let page = admit(68, 88, map).expect("the second picture");
        assert!(map + page > frame.max_rows);
        assert!(admit(110, 110, 4 * 3079).is_ok());
        assert!(matches!(
            admit(110, 110, 4 * 3079 + 1),
            Err(VisionWordRefusal::RowsPastRegion(_))
        ));
    }

    /// **What the tower does not take is refused before any work**: a mel window, another patch
    /// vector, an odd or empty side, a side past 128, a grid that does not multiply to the patches
    /// and a buffer of another length.
    #[test]
    fn a_window_the_tower_does_not_take_is_refused() {
        let seat = VisionSeat::default();
        let invalid = |result: Result<usize, VisionWordRefusal>| {
            matches!(result, Err(VisionWordRefusal::Invalid(_)))
        };
        let mel = ImageWindow {
            flags: 0,
            cut_ms: 0,
            bins: 80,
            frames: 3000,
            grid_width: 0,
            grid_height: 0,
        };
        assert!(matches!(
            admit_window(&mel, 80 * 3000, &WindowFrame::of_qwen(PATCH, 4096), &seat),
            Err(VisionWordRefusal::Invalid(why)) if why.contains("mel window")
        ));
        assert!(invalid(admitted(
            window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 1024, 8, 6),
            &seat
        )));
        assert!(invalid(admitted(
            window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 7, 6),
            &seat
        )));
        assert!(invalid(admitted(
            window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 130, 2),
            &seat
        )));
        let mut lying = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 8, 6);
        lying.frames = 50;
        assert!(invalid(admitted(lying, &seat)));
        let image = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 8, 6);
        assert!(invalid(admit_window(
            &image,
            48 * 768 - 1,
            &WindowFrame::of_qwen(PATCH, 4096),
            &seat
        )));
    }

    /// Qwen 3.8's projection: 5,120 half values, 10,240 bytes a row.
    const WIDTH: usize = 5120;
    /// A narrow row for the pool tests: 2,048 half values, one unit a row.
    const NARROW: usize = 2048;

    /// **A pool in plain host memory**, standing in for the card's host allocation.
    struct Plain(Vec<u8>);

    impl RegionStorage for Plain {
        fn allocated(&self) -> u64 {
            self.0.len() as u64
        }

        fn view_mut(&mut self, offset: usize, length: usize) -> io::Result<&mut [u8]> {
            self.0
                .get_mut(offset..offset + length)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "past the pool"))
        }

        fn read_into(&self, offset: usize, into: &mut [u8]) -> io::Result<()> {
            into.copy_from_slice(
                self.0
                    .get(offset..offset + into.len())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "past the pool"))?,
            );
            Ok(())
        }
    }

    /// A pool of `units` units of narrow rows over `seats` seats.
    fn pool(units: usize, seats: usize) -> RowPool<Plain> {
        RowPool::new(Plain(vec![0_u8; units * 4096]), seats, NARROW)
    }

    /// `rows` narrow rows of a pattern of their own, so a moved or lost byte shows.
    fn pattern(seed: u8, rows: usize) -> Vec<u8> {
        (0..rows * NARROW * 2)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed) ^ (i >> 9) as u8)
            .collect()
    }

    /// Grows `seat` by the rows of `bytes`, written after the `held` it holds.
    fn grow(
        pool: &mut RowPool<Plain>,
        seat: usize,
        held: usize,
        bytes: &[u8],
    ) -> Result<(), GrowRefusal<()>> {
        pool.grow(seat, held, bytes.len() / (NARROW * 2), |rows| {
            rows.copy_from_slice(bytes);
            Ok(())
        })
    }

    fn read(pool: &RowPool<Plain>, seat: usize, rows: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0_u8; rows * NARROW * 2];
        pool.read(seat, 0, rows, &mut bytes)?;
        Ok(bytes)
    }

    fn range(start: u64, units: u64) -> Option<PoolRange> {
        Some(PoolRange { start, units })
    }

    /// **The pool and a region in units**: Qwen 3.8's pool is two whole seats, 83,886,080 bytes,
    /// whatever the seats; a row is 10,240 bytes, so one row takes three units, the 8 x 6 window's
    /// 12 rows exactly 30 and 21 rows 53.
    #[test]
    fn the_pool_is_two_of_the_largest_images_and_a_region_whole_units() {
        assert_eq!(pool_bytes(2, 4096, WIDTH), 83_886_080);
        assert_eq!(pool_bytes(2, 4096, WIDTH), 2 * (40 << 20));
        assert_eq!(region_units(0, WIDTH), 0);
        assert_eq!(region_units(1, WIDTH), 3);
        assert_eq!(region_units(12, WIDTH), 30);
        assert_eq!(region_units(21, WIDTH), 53);
        assert_eq!(region_units(4096, WIDTH), 10_240);
    }

    /// **Two windows appended into one seat**: no range at first, then the first window's rows at
    /// the pool's start, then a new range of both windows' rows past it into which the first
    /// window's rows were carried bit for bit, the old range given back; the pool's bytes never
    /// move, the bytes in use are the one range's.
    #[test]
    fn a_second_window_moves_the_region_and_keeps_the_first_windows_rows() {
        let mut pool = pool(16, 2);
        assert_eq!((pool.pool_bytes(), pool.bytes_in_use()), (16 * 4096, 0));
        let (first, second) = (pattern(7, 3), pattern(91, 2));
        assert!(grow(&mut pool, 0, 0, &first).is_ok());
        assert_eq!(pool.ranges().range(0), range(0, 3));
        assert!(grow(&mut pool, 0, 3, &second).is_ok());
        assert_eq!(
            pool.ranges().range(0),
            range(3, 5),
            "a new range past the old"
        );
        assert_eq!(
            (pool.pool_bytes(), pool.bytes_in_use()),
            (16 * 4096, 5 * 4096)
        );
        let both = read(&pool, 0, 5).expect("five rows");
        assert!(
            both[..first.len()] == first[..],
            "the first window's rows moved"
        );
        assert!(
            both[first.len()..] == second[..],
            "the second window's rows"
        );
        // rows from the middle, as an attached text model's prefill reads a later run
        let mut later = vec![0_u8; 2 * NARROW * 2];
        pool.read(0, 3, 2, &mut later)
            .expect("the second window's rows");
        assert!(later == second);
        // the freed start takes a third window that fits it, and seat 0's rows are untouched
        assert!(grow(&mut pool, 1, 0, &pattern(5, 3)).is_ok());
        assert_eq!(pool.ranges().range(1), range(0, 3), "first fit");
        assert!(read(&pool, 0, 5).is_ok_and(|rows| rows == both));
        assert!(read(&pool, 1, 3).is_ok_and(|rows| rows == pattern(5, 3)));
        // a grown range never lands on the rows it is carried from, moving down as well as up
        let mut pool = self::pool(16, 2);
        assert!(grow(&mut pool, 1, 0, &pattern(1, 5)).is_ok());
        assert!(grow(&mut pool, 0, 0, &first).is_ok());
        assert_eq!(pool.ranges().range(0), range(5, 3));
        pool.release(1);
        assert!(grow(&mut pool, 0, 3, &second).is_ok());
        assert_eq!(pool.ranges().range(0), range(0, 5), "into the freed start");
        assert!(read(&pool, 0, 5).is_ok_and(|rows| rows == both));
        assert!(read(&pool, 1, 1).is_err(), "seat 1 holds no range");
        assert!(read(&pool, 1, 0).is_ok_and(|rows| rows.is_empty()));
        assert!(
            pool.read(0, 4, 2, &mut [0_u8; 2 * NARROW * 2]).is_err(),
            "past the range"
        );
    }

    /// **A dropped range goes back to the pool and is taken again**: the bytes in use return to
    /// zero, the rows are no longer readable, and the next window takes the range from the start.
    #[test]
    fn a_dropped_range_goes_back_and_is_taken_again() {
        let mut pool = pool(8, 2);
        let first = pattern(3, 3);
        assert!(grow(&mut pool, 0, 0, &first).is_ok());
        assert!(grow(&mut pool, 1, 0, &pattern(4, 2)).is_ok());
        assert_eq!(pool.bytes_in_use(), 5 * 4096);
        pool.release(0);
        assert_eq!(pool.bytes_in_use(), 2 * 4096, "seat 0's range given back");
        assert!(read(&pool, 0, 1).is_err());
        pool.release(1);
        pool.release(1);
        pool.release(9);
        assert_eq!(
            pool.bytes_in_use(),
            0,
            "every range given back, twice and past the seats"
        );
        assert_eq!(pool.pool_bytes(), 8 * 4096, "the pool itself stays");
        assert!(grow(&mut pool, 1, 0, &first).is_ok());
        assert_eq!(pool.ranges().range(1), range(0, 3));
        assert!(read(&pool, 1, 3).is_ok_and(|rows| rows == first));
    }

    /// **Two seats fill the pool, and a window with no room is `tower-region-exhausted` and moves
    /// nothing**: the writer is never asked, the seat's range and rows and the bytes in use stay as
    /// they were, and once the other seat gives its range back the same window lands.
    #[test]
    fn a_full_pool_is_exhausted_and_moves_nothing() {
        let mut pool = pool(10, 2);
        let (first, other) = (pattern(5, 4), pattern(6, 4));
        assert!(grow(&mut pool, 0, 0, &first).is_ok());
        assert!(grow(&mut pool, 1, 0, &other).is_ok());
        // two units free; five rows beside the held four need five
        let mut written = false;
        let refused = pool.grow(0, 4, 1, |_| -> Result<(), ()> {
            written = true;
            Ok(())
        });
        assert!(matches!(
            &refused,
            Err(GrowRefusal::Exhausted(why))
                if why.contains("tower-region-exhausted") && !why.contains("fragmented")
        ));
        assert!(!written, "nothing written past the pool");
        let unchanged = |pool: &RowPool<Plain>| {
            pool.ranges().range(0) == range(0, 4)
                && read(pool, 0, 4).is_ok_and(|rows| rows == first)
        };
        assert!(unchanged(&pool));
        assert_eq!(pool.bytes_in_use(), 8 * 4096);
        // a writer's refusal: the new range is never recorded, the held one kept
        pool.release(1);
        assert!(matches!(
            pool.grow(0, 4, 1, |_| Err(())),
            Err(GrowRefusal::Write(()))
        ));
        assert!(unchanged(&pool));
        assert_eq!(pool.bytes_in_use(), 4 * 4096);
        // the other seat's range given back, the same window lands
        let added = pattern(8, 1);
        assert!(grow(&mut pool, 0, 4, &added).is_ok());
        assert_eq!(pool.ranges().range(0), range(4, 5));
        let all = read(&pool, 0, 5).expect("five rows");
        assert!(all[..first.len()] == first[..] && all[first.len()..] == added[..]);
    }

    /// **Free units that are not contiguous do not make a range**: refused by name, `fragmented`,
    /// the seat unchanged; a cut capacity (the tests' hook) is a pool that small.
    #[test]
    fn a_fragmented_pool_refuses_by_name() {
        let mut pool = pool(6, 3);
        assert!(grow(&mut pool, 0, 0, &pattern(1, 2)).is_ok());
        assert!(grow(&mut pool, 1, 0, &pattern(2, 2)).is_ok());
        assert!(grow(&mut pool, 2, 0, &pattern(3, 1)).is_ok());
        pool.release(0);
        // units 0..2 and 5..6 are free, three in all, none three long
        assert_eq!(pool.ranges().first_fit(3), None);
        assert_eq!(pool.ranges().first_fit(2), Some(0));
        let refused = grow(&mut pool, 0, 0, &pattern(4, 3));
        assert!(matches!(
            &refused,
            Err(GrowRefusal::Exhausted(why))
                if why.contains("tower-region-exhausted") && why.contains("fragmented")
        ));
        assert_eq!(pool.ranges().range(0), None, "the seat holds nothing still");
        // seat 2 cannot grow to two rows beside its own: 0..2 holds it
        assert!(grow(&mut pool, 2, 1, &pattern(5, 1)).is_ok());
        assert_eq!(pool.ranges().range(2), range(0, 2));
        assert!(read(&pool, 2, 2).is_ok_and(|rows| rows[..NARROW * 2] == pattern(3, 1)[..]));
        // the tests' hook: a pool cut to three units holds no fourth
        let mut small = self::pool(8, 1);
        small.set_capacity(3 * 4096);
        assert!(grow(&mut small, 0, 0, &pattern(6, 3)).is_ok());
        assert!(matches!(
            grow(&mut small, 0, 3, &pattern(6, 1)),
            Err(GrowRefusal::Exhausted(_))
        ));
        small.set_capacity(u64::MAX);
        assert_eq!(small.ranges().capacity(), 8, "at most the pool's own units");
    }

    /// **Rows held past a seat's range and a seat past the tower's are refused, moving nothing.**
    #[test]
    fn a_grow_that_cannot_carry_its_rows_is_refused() {
        let mut pool = pool(8, 1);
        assert!(matches!(
            grow(&mut pool, 0, 3, &pattern(1, 2)),
            Err(GrowRefusal::Carry(_))
        ));
        assert!(matches!(
            grow(&mut pool, 1, 0, &pattern(1, 2)),
            Err(GrowRefusal::Carry(_))
        ));
        assert_eq!(pool.bytes_in_use(), 0);
    }

    /// **A promise cuts the range now and the windows write into it in place**: five rows reserved,
    /// two windows of three and two rows land in that range without a move, their bytes as written;
    /// a window past the promise falls back to a new range, the rows carried.
    #[test]
    fn a_reserved_range_takes_its_windows_in_place() {
        let mut pool = pool(16, 2);
        assert_eq!(pool.reserve(0, 5), None, "granted");
        assert_eq!(pool.ranges().range(0), range(0, 5));
        assert_eq!(pool.bytes_in_use(), 5 * 4096, "the promise is held");
        let (first, second) = (pattern(11, 3), pattern(12, 2));
        assert!(grow(&mut pool, 0, 0, &first).is_ok());
        assert_eq!(pool.ranges().range(0), range(0, 5), "no move");
        assert!(grow(&mut pool, 0, 3, &second).is_ok());
        assert_eq!(pool.ranges().range(0), range(0, 5), "no move");
        let both = read(&pool, 0, 5).expect("five rows");
        assert!(both[..first.len()] == first[..] && both[first.len()..] == second[..]);
        // past the promise: a new range of six, the five carried
        let third = pattern(13, 1);
        assert!(grow(&mut pool, 0, 5, &third).is_ok());
        assert_eq!(pool.ranges().range(0), range(5, 6));
        let all = read(&pool, 0, 6).expect("six rows");
        assert!(all[..both.len()] == both[..] && all[both.len()..] == third[..]);
        assert_eq!(pool.bytes_in_use(), 6 * 4096);
    }

    /// **A promise with no contiguous range answers its shortfall in rows**, the seat's range as it
    /// was: the rows wanted and the rows of the longest gap (the seat's own range counted free), or
    /// the pool's own rows for a promise past the whole pool; rows of wide rows are whole rows.
    #[test]
    fn a_promise_with_no_range_answers_its_shortfall_in_rows() {
        let mut pool = pool(8, 3);
        assert_eq!(pool.reserve(0, 3), None);
        assert_eq!(pool.reserve(1, 3), None);
        assert_eq!(
            pool.reserve(2, 3),
            Some((3, 2)),
            "units 6..8 are the longest gap"
        );
        assert_eq!(pool.ranges().range(2), None);
        pool.release(0);
        // 0..3 and 6..8 free: three fit at the start
        assert_eq!(pool.reserve(2, 3), None);
        assert_eq!(pool.ranges().range(2), range(0, 3));
        // four do not; the seat's own three count as free, and it keeps them
        assert_eq!(pool.reserve(2, 4), Some((4, 3)));
        assert_eq!(pool.ranges().range(2), range(0, 3));
        // more than the whole pool: the pool's rows
        assert_eq!(pool.reserve(2, 100), Some((100, 8)));
        assert_eq!(pool.ranges().range(2), range(0, 3));
        // a promise of more rows replaces the seat's own where they fit beside it
        pool.release(1);
        assert_eq!(pool.reserve(2, 5), None);
        assert_eq!(pool.ranges().range(2), range(0, 5));
        // a seat past the tower's is never granted
        assert_eq!(pool.reserve(7, 1), Some((1, 0)));
        // Nano's pool: one request may take all of it, and is told how many rows it has where it asks for one more
        let rows = NANO_POOL_IMAGES * 3079;
        let bytes = pool_bytes(NANO_POOL_IMAGES, 3079, 3072) as usize;
        let mut nano = RowPool::new(Plain(vec![0_u8; bytes]), 1, 3072);
        assert_eq!(nano.reserve(0, rows), None);
        assert_eq!(nano.reserve(0, rows + 1), Some((rows + 1, rows)));
        // wide rows: 4 rows of 10,240 bytes fill 10 units, a fifth does not fit, room 4
        let mut wide = RowPool::new(Plain(vec![0_u8; 10 * 4096]), 1, WIDTH);
        assert_eq!(wide.reserve(0, 5), Some((5, 4)));
        assert_eq!(wide.reserve(0, 4), None);
        assert_eq!(wide.ranges().range(0), range(0, 10));
    }

    /// **A promise of zero gives the range back, and a seat is promised again after**: harmless
    /// with nothing held.
    #[test]
    fn a_zero_promise_gives_the_range_back() {
        let mut pool = pool(8, 2);
        assert_eq!(pool.reserve(0, 0), None, "nothing held: harmless");
        assert_eq!(pool.reserve(0, 4), None);
        assert_eq!(pool.reserve(1, 2), None);
        assert_eq!(pool.reserve(0, 0), None);
        assert_eq!(pool.ranges().range(0), None);
        assert_eq!(pool.bytes_in_use(), 2 * 4096);
        assert_eq!(pool.reserve(0, 0), None, "twice");
        // promised again, after a window and its drop
        assert_eq!(pool.reserve(0, 3), None);
        assert!(grow(&mut pool, 0, 0, &pattern(2, 3)).is_ok());
        pool.release(0);
        assert_eq!(pool.reserve(0, 4), None);
        assert_eq!(
            pool.ranges().range(0),
            range(0, 4),
            "the start, freed twice"
        );
        assert!(read(&pool, 1, 0).is_ok());
    }

    /// **The host's order** for one request: `drop_cross`, the promise of every window's rows,
    /// each window in order into the promised range in place, then `drop_cross` and a zero promise;
    /// another seat's rows are untouched throughout and the pool holds only them at the end.
    #[test]
    fn the_hosts_order_drop_reserve_encode_drop_release() {
        let mut pool = pool(16, 2);
        let other = pattern(40, 4);
        assert_eq!(pool.reserve(1, 4), None);
        assert!(grow(&mut pool, 1, 0, &other).is_ok());
        for round in 0..2_u8 {
            pool.release(0);
            assert_eq!(pool.reserve(0, 5), None);
            let start = pool.ranges().range(0).map(|range| range.start);
            let (first, second) = (pattern(round, 2), pattern(round + 50, 3));
            assert!(grow(&mut pool, 0, 0, &first).is_ok());
            assert!(grow(&mut pool, 0, 2, &second).is_ok());
            assert_eq!(
                pool.ranges().range(0).map(|range| range.start),
                start,
                "in place"
            );
            let both = read(&pool, 0, 5).expect("five rows");
            assert!(both[..first.len()] == first[..] && both[first.len()..] == second[..]);
            pool.release(0);
            assert_eq!(pool.reserve(0, 0), None);
            assert_eq!(pool.bytes_in_use(), 4 * 4096, "only the other seat's rows");
            assert!(read(&pool, 1, 4).is_ok_and(|rows| rows == other));
        }
    }

    /// The Qwen 3.8 block's geometry is the engine's; a merge of three and an image past one
    /// window are refused by name.
    #[test]
    fn the_qwen38_block_is_the_engines_shape() {
        let vision = VisionMetadata {
            hidden: 1152,
            heads: 16,
            feed_forward: 4304,
            blocks: 27,
            channels: 3,
            patch_size: 16,
            position_side: 48,
            spatial_merge: 2,
            projection: 5120,
            min_rows: 8,
            max_rows: 4096,
            epsilon_bits: 1e-6_f32.to_bits(),
            rope_theta_bits: 10_000.0_f32.to_bits(),
            image_mean_bits: [0.5_f32.to_bits(); 3],
            image_std_bits: [0.5_f32.to_bits(); 3],
        };
        let shape = shape_of(&vision).expect("the engine's shape");
        assert_eq!(
            (
                shape.hidden,
                shape.patch_values,
                shape.output_width,
                shape.position_side
            ),
            (1152, 768, 5120, 48)
        );
        assert!(
            shape_of(&VisionMetadata {
                spatial_merge: 3,
                ..vision.clone()
            })
            .is_err()
        );
        assert!(
            shape_of(&VisionMetadata {
                heads: 18,
                ..vision
            })
            .is_err()
        );
    }
}
